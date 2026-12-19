"""Original dance phrases on a musical clock. No source choreography is copied."""
import copy,itertools
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from primitive_stream import rand, FLIP, WORLD, skeleton, scale_rig, appearance, support_limit
import primitive_v2 as v2
import primitive_floor as floor
import primitive_contacts as gate
import dance_steps, dance_arms, dance_torso

STYLES=('odottemita','kpop','fusion')
LANES={'steps':dance_steps,'torso':dance_torso,'arms':dance_arms}
TRAVEL=('planted','half_turn','full_turn','cross_stage','runway','diagonal','turn_out')
TRANSITIONS=('hop','jumping_jack','lateral_jump','forward_jump','half_kneel','kneel','sit_back')
BPM={'odottemita':(120,156),'kpop':(90,140),'fusion':(88,158)}
ARMCOLS=(33,37,41,45,60,64,68,72)

def vocab(style,lane):
    group=LANES[lane]
    values={'odottemita':group.JP,'kpop':group.KR,'fusion':group.JP+group.KR}[style]
    return values+TRAVEL if lane=='steps' else values

def clock(n,lag,swing,attack=0.):
    # Positive lag delays this layer. Taper at both ends without wrapping a pose.
    if abs(lag)>.5 or abs(swing)>.06:raise ValueError('Unsafe beat warp')
    b=np.linspace(0,8,n)
    w=floor.smooth(np.minimum(b,8-b)/1.9)
    b=b+w*(-lag+swing*(1-np.cos(2*np.pi*b))*.5)
    if not 0<=attack<=.76:raise ValueError('Unsafe accent')
    b-=attack*np.sin(2*np.pi*b)/(2*np.pi)
    if not (np.diff(b)>0).all():raise ValueError('Non-monotone beat warp')
    return b

def _pick(seed,index,j,style,lane,attempt):
    # Balanced shuffled bags, each lane and cycle independent.
    options=vocab(style,lane)
    if lane=='steps':
        options=options[:-len(TRAVEL)]*2+TRAVEL
    cycle,slot=divmod(index+j*5,len(options))
    r=rand(seed,cycle,j,style,lane,attempt)
    return str(r.permutation(options)[slot])

def score(seed,index,style='kpop',frames=240,bpm=None,eights=None,forces=None,attempt=0,breaks=None,first=0):
    if style not in STYLES:raise ValueError(style)
    low,high=BPM[style]
    if bpm is None:bpm=int(rand(seed,index,'bpm',style).integers(low,high+1))
    if not 80<=bpm<=160:raise ValueError('Expected 80 to 160 BPM')
    length=14400./bpm
    boundary=lambda j:round((first+j)*length)-round(first*length)
    if eights is None:
        if frames<90:raise ValueError('Dance windows must span at least 90 frames')
        eights=int(np.ceil(frames/length))
    else:
        if not isinstance(eights,int) or eights<1:raise ValueError('Invalid phrase count')
        frames=boundary(eights)
    total=boundary(eights)
    start=int(rand(seed,index,style,'offset').integers(0,total-frames+1))
    forces=forces or {}
    for key,op in forces.items():
        if key not in LANES or op not in vocab('fusion',key):raise ValueError((key,op))
    plan=dict(version=3,seed=int(seed),index=int(index),style=style,fps=30,frames=int(frames),
              offset=start,bpm=float(bpm),first=int(first),attempt=int(attempt),phrases=[])
    if breaks and any(k not in range(eights) for k in breaks):raise ValueError('Break outside score')
    for j in range(eights):
        a,b=boundary(j),boundary(j+1)
        if breaks and j in breaks:
            op=breaks[j]
            if op not in TRANSITIONS:raise ValueError(op)
            sub=v2.score(seed,index*8192+j,b-a,op,attempt)['phrases'][0]
            plan['phrases'].append(dict(start=a,end=b,break_pose=sub))
            continue
        r=rand(seed,index,style,j,attempt,'beat')
        d=int(r.choice([-1,1]))
        phrase=dict(start=a,end=b)
        for key in LANES:
            op=forces.get(key) or _pick(seed,index,j,style,key,attempt)
            lag=0. if key=='steps' else float(r.choice([0.,0.,0.,-.25,.25,-.5,.5]))
            phrase[key]=dict(op=op,lag=lag,swing=float(r.uniform(-.041,.041)),
                             strength=float(r.uniform(.63,1.)),seed=int(r.integers(2**30)),
                             direction=d if key=='steps' or r.random()<.70 else -d)
        phrasing(phrase,bpm)
        # Reprise the hook with the same lower-body score but a new gesture.
        if j%4==2 and 'break_pose' not in plan['phrases'][j-2]:
            source=plan['phrases'][j-2]
            for k in ('torso','steps'):phrase[k]=copy.deepcopy(source[k])
            if not forces.get('arms') and phrase['arms']['op']==source['arms']['op']:
                opts=vocab(style,'arms')
                phrase['arms']['op']=opts[(opts.index(phrase['arms']['op'])+1)%len(opts)]
        plan['phrases'].append(phrase)
    return plan

def phrasing(p,bpm):
    """Draw independent variations in accent timing, torso facing and arm tempo."""
    for k in LANES:
        spec=p[k]
        r=rand(spec['seed'],'phrasing')
        spec['attack']=float(r.uniform(0.,.48 if k=='steps' else .28))
        if k=='steps':
            spec['lift']=float(r.choice([0.,0.,.09,.15,.22,.28]))
            spec['sweep']=float(r.uniform(-.13,.14))
        if k=='arms':
            spec['double']=bool(bpm<=136 and r.random()<.31 and spec['op'] not in dance_arms.FAST)
            spec['follow']=str(r.choice(['both']*8+['L','R']))
            spec['inward']=float(r.choice([0.,0.,8.,14.,21.,28.,35.]))
        if k=='torso':
            spec['isolation']=float(r.choice([0,0,13,20,28,33]))
            spec['reach']=float(r.choice([0,0,5,11,16,24]))
            spec['drop']=float(r.choice([0,0,.045,.086,.125]))
            spec['facing']=float(r.choice([0,0,9,16,23]))

def travel(z,rig,op,beat,f,d,seed):
    # Move one foot at a time around a shared turn center. Last two landings close.
    n=len(z)
    total=d*{'full_turn':360.,'half_turn':180.}.get(op,0.)
    distance=np.array({'cross_stage':[1.19*d,0.,0.],'runway':[0.,0.,1.97*d],
                       'diagonal':[.82*d,0.,1.39]}.get(op,[0.,0.,0.]))*f
    def bearing(u):
        if op=='turn_out':return 83*d*f*np.sin(np.pi*u)**2
        if op=='diagonal':return 32*d*np.sin(np.pi*u)
        return total*u
    heading=bearing(beat/8)
    root=distance*beat[:,None]/8
    root[:,1]=-.035-.047*f*np.sin(np.pi*beat)**2
    if op=='planted':
        heading*=0
        root[:,1]=-.035
    z[:,10:13]=root/WORLD
    for side,s,col in [('L',1,53),('R',-1,80)]:
        rest=rig.orig[side+'Foot']
        home=rest+[s*.042,0.,0.]
        xyz=np.tile(home,(n,1))
        turn=np.zeros(n)
        if op!='planted':
            for j in range(0 if s==d else 1,8,2):
                progress=np.clip((beat-j-.04)/.92,0.,1.)
                alpha=floor.smooth(progress)
                u=(j+1.50)/8 if j<6 else 1.
                target=Rotation.from_euler('y',bearing(u),degrees=True).apply(home)+distance*u
                xyz=xyz+(target-xyz)*alpha[:,None]
                xyz[:,1]+=.061*f*np.sin(np.pi*progress)**2
                turn=turn+(bearing(u)-turn)*alpha
        z[:,col:col+3]=(xyz-rest)/WORLD
        z[:,col+3:col+7]=v2.steps._quat(turn+s*12.)
        z[:,col-4:col]=v2.steps._quat(heading+s*12.)
    return heading

def args(track,n):
    if not .55<=track['strength']<=1. or track['direction'] not in (-1,1):raise ValueError(track)
    return (track['op'],clock(n,track['lag'],track['swing'],track.get('attack',0.)),
            track['strength'],track['direction'],track['seed'])

def inflect(u,spec,n):
    """Counterrotation, changes of level and a forward reach on independent beats."""
    if not spec.get('isolation') and not any(spec.get(k) for k in ('drop','reach','facing')):return
    t=args(spec,n)[1]
    r=rand(spec['seed'],'torso_accent')
    gain=spec['strength']*floor.smooth(np.minimum(t,8-t)/.91)
    wave=np.sin(2*np.pi*t/r.choice([4,8])+r.uniform(-np.pi,np.pi))
    mark=np.sin(np.pi*(t-r.uniform(-.5,.5))/r.choice([2,4]))**4
    accent=spec['direction']*gain*wave
    facing=spec['facing']*accent
    separation=spec['isolation']*accent
    u['chest']=np.clip(u['chest']+separation,-42,42)
    u['twist']=np.clip(u['twist']+facing-.38*separation,-36,36)
    u['look']=np.clip(u['look']-.46*(facing+separation),-38,38)
    u['pitch']=np.clip(u['pitch']+spec['reach']*gain*mark,-20.,43.)
    u['descent']=np.minimum(.355,u['descent']+spec['drop']*gain*mark)

def gestures(z,rig,spec):
    op,t,f,d,seed=args(spec,len(z))
    cols=(33,37,41,45) if spec.get('follow')=='R' else (60,64,68,72)
    resting=z.copy()
    if spec.get('double'):
        mid=int(np.argmin(abs(t-4.)))
        for i,j in [(0,mid+1),(mid,len(z))]:
            ticks=(t[i:j]-t[i])/(t[j-1]-t[i])*8
            dance_arms.apply(z[i:j],rig,op,ticks,f,d if i==0 else -d,seed+i)
    else:
        dance_arms.apply(z,rig,op,t,f,d,seed)
    if spec.get('follow','both')!='both':
        # A supporting arm may remain low despite an energetic hip or hand accent.
        hold=floor.smooth(np.minimum(t,8-t)/1.1)
        v2.edge_mix(z,resting,1.-.86*hold,cols)
    if spec.get('inward',0):
        # Vary the width of a gesture while keeping its timing and elbow bend.
        amount=spec['inward']*floor.smooth(np.minimum(t,8-t)/1.1)
        for s,k in [(1,37),(-1,64)]:
            local=Rotation.from_quat(z[:,k:k+4]*FLIP)
            yaw=Rotation.from_euler('y',(-s*amount)[:,None],degrees=True)
            z[:,k:k+4]=(yaw*local).as_quat()*FLIP

def accents(z,spec,yaw):
    """Vary the free ankle between fixed landings, leaving every contact intact."""
    if not spec.get('lift'):return
    r=rand(spec['seed'],'ankle')
    for sign,k in [(1,53),(-1,80)]:
        for i,j in gate._events(z[:,k+1]>.0001):
            if j-i<7 or r.random()<.28:continue
            amplitude=spec['lift']*min(1.,(j-i)/14)
            height=.105*z[i:j,k+1]
            amplitude=min(amplitude,.37-height.max())
            if amplitude<.025 or height.max()>.17:continue
            u=np.arange(1,j-i+1)/(j-i+1)
            wave=np.sin(np.pi*u)**2
            local=np.array([.32*sign*amplitude,amplitude,spec['sweep']*(amplitude/.25)])
            delta=Rotation.from_euler('y',yaw[i:j,None],degrees=True).apply(local)
            z[i:j,k:k+3]+=wave[:,None]*delta/WORLD
            # Point the free toe only after clearing the ground.
            rot=Rotation.from_quat(z[i:j,k+3:k+7]*FLIP)
            angle=wave*amplitude*(72 if spec['sweep']<0 else 34)
            z[i:j,k+3:k+7]=(rot*Rotation.from_euler('x',angle[:,None],degrees=True)).as_quat()*FLIP

def clear_arms(z,rig):
    """Local shoulder corrections in world coordinates. Keep elbows, wrists and supports intact."""
    pts,axes=gate._points(z,rig)
    obstacles=[(pts[s+'Thigh'],pts[s+'Calf'],.100) for s in 'LR']
    obstacles.extend([(pts['Pelvis'],pts['Spine2'],.111),(pts['Spine2'],pts['Neck'],.108)])
    frac=np.linspace(.2,1.,5)[None,:,None]
    n=len(z)
    taper=floor.smooth(np.minimum(np.arange(n),np.arange(n)[::-1])/6.)
    for s,k in [('L',33),('R',60)]:
        sh,elbow,hand=[pts[s+name] for name in ('UpperArm','Forearm','Hand')]
        samples=np.concatenate([a[:,None]+(b-a)[:,None]*frac for a,b in
                                [(sh,elbow),(elbow,hand)]],1)
        delta=Rotation.identity(n)
        for _ in range(5):
            torque=np.zeros((n,3))
            for a,b,radius in obstacles:
                v=(b-a)[:,None]
                offset=samples-a[:,None]
                t=(v*offset).sum(-1)/np.maximum(1e-10,(v*v).sum(-1))
                gap=offset-t.clip(0,1)[...,None]*v
                dist=np.linalg.norm(gap,axis=2)
                idx=np.arange(n),dist.argmin(1)
                if dist.min()>radius:continue
                normal=gap[idx]/np.maximum(dist[idx][:,None],.0001)
                grad=np.cross(samples[idx]-sh,normal)
                torque+=grad*((radius-dist[idx]).clip(0)/(.006+(grad*grad).sum(1)))[:,None]
            if not torque.any():break
            rv=gaussian_filter1d(torque,1.8,axis=0)*taper[:,None]
            rv*=np.minimum(1,.17/np.maximum(np.linalg.norm(rv,axis=1,keepdims=True),1e-7))
            change=Rotation.from_rotvec(rv)
            proposed=change*delta
            vec=proposed.as_rotvec()
            vec*=np.minimum(1,.44/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-7))
            next_delta=Rotation.from_rotvec(vec)
            matrix=(next_delta*delta.inv()).as_matrix()
            samples=sh[:,None]+(samples-sh[:,None])@matrix.transpose(0,2,1)
            delta=next_delta
        frame=Rotation.from_matrix(axes[:,1])*Rotation.from_quat(z[:,k:k+4]*FLIP)
        local=Rotation.from_quat(z[:,k+4:k+8]*FLIP)
        z[:,k+4:k+8]=(frame.inv()*delta*frame*local).as_quat()*FLIP

def phrase(p,rig,cal,pre,body,into=False,out=False):
    n=p['end']-p['start']
    if 'break_pose' in p:
        sub=p['break_pose']
        if sub['end']-sub['start']!=n:raise ValueError('Invalid break length')
        return v2.compile_phrase(sub,rig,cal,pre,body)
    z=v2.neutral(n,rig)
    stepper=travel if p['steps']['op'] in TRAVEL else dance_steps.apply
    yaw=stepper(z,rig,*args(p['steps'],n))
    accents(z,p['steps'],yaw)
    u=dance_torso.curves(*args(p['torso'],n))
    inflect(u,p['torso'],n)
    if 'pelvic_study' in p:
        from grid5_curves import apply_study
        apply_study(u,p['pelvic_study'],args(p['torso'],n)[1])
    turn=np.deg2rad(yaw)
    lift=np.maximum(z[:,54],z[:,81])*.105
    weight=np.clip(lift/.09,0.,1.)
    shift=u['shift']*(1-.38*weight)
    depth=u['descent']*(1-.24*weight)
    surge=u['surge']-.07*np.sin(np.deg2rad(u['pitch']))-.115*depth
    z[:,10]+=(shift*np.cos(turn)+surge*np.sin(turn))/.105
    z[:,12]-=(-shift*np.sin(turn)+surge*np.cos(turn))/.105
    z[:,11]=np.maximum(-.49,z[:,11]*.105-depth)/.105
    def put(k,y,x,r):
        z[:,k:k+4]=Rotation.from_euler('YXZ',np.c_[y,x,r],degrees=True).as_quat()*FLIP
    put(13,yaw+u['twist'],u['pelvis_pitch'],u['roll'])
    put(17,yaw+u['twist']+.57*u['chest'],u['pitch']*.78,u['lean']*.70)
    put(21,.43*u['chest'],u['pitch']*.22+u['chest_pitch'],u['lean']*.30)
    put(25,u['look']*.65,u['nod']-.37*u['pitch'],-.23*u['lean'])
    put(29,u['look']*.35,np.zeros(n),np.zeros(n))
    hip=Rotation.from_quat(z[:,13:17]*FLIP)
    for k in (49,76):
        z[:,k:k+4]=(hip.inv()*Rotation.from_quat(z[:,k:k+4]*FLIP)).as_quat()*FLIP
    # Hold the same lower body when the arm choreography is changed. Balance
    # with a reference arm pose, then verify the actual arms against the gate.
    neutral=z.copy()
    edge=floor.smooth(np.minimum(np.arange(n),np.arange(n)[::-1])/7.)
    support_limit(z,rig)
    v2.transfer(z,rig,edge)
    z[:,11]=edge*z[:,11]+(1-edge)*neutral[:,11]
    gestures(z,rig,p['arms'])
    blend=np.ones(n)
    if into:blend*=floor.smooth(np.arange(n)/8)
    if out:blend*=floor.smooth(np.arange(n)[::-1]/8)
    if into or out:
        v2.edge_mix(z,neutral,blend,ARMCOLS)
        z[:,11]+=(cal['stance']+.035)*(1-blend)/.105
    clear_arms(z,rig)
    c={'air':np.zeros(n,bool)}
    for side,k in [('L',53),('R',80)]:
        mask=z[:,k+1]<1.e-6
        z[:,k+1]+=cal['sole']/.105
        c[side+'Foot']=np.where(mask[:,None],rig.orig[side+'Foot']+z[:,k:k+3]*WORLD,np.nan)
    z[:,11]+=cal['sole']/.105
    return z,c,Rotation.from_euler('y',yaw[-1],degrees=True)

def compile_plan(plan,cfg,strict=True):
    if plan['version']!=3 or plan['fps']!=30 or not 80<=plan['bpm']<=160:raise ValueError('Invalid dance clock')
    rig,pre=scale_rig(skeleton(cfg['body']),*cfg['factors'])
    cal=v2.calibration(cfg,rig)
    phrases=plan['phrases']
    n=phrases[-1]['end']
    l=plan['offset'];r=l+plan['frames']
    if not 0<=l<r<=n or r-l<90:raise ValueError('Invalid score excerpt')
    z=np.empty((n,87),'f')
    c={k:np.full((n,3),np.nan) for k in gate.JOINTS}
    c['air']=np.zeros(n,bool)
    x,z0,y=plan.get('origin',[0,0,0])
    rot=Rotation.from_euler('y',y,degrees=True)
    origin=np.array([x,0.,z0])
    start=plan.get('first',0)
    length=14400./plan['bpm']
    for j,p in enumerate(phrases):
        a,b=p['start'],p['end']
        if (a,b)!=tuple(round((start+k)*length)-round(start*length) for k in (j,j+1)):
            raise ValueError('Beat boundaries do not match score tempo')
        part,contact,yaw=phrase(p,rig,cal,pre,cfg['body'],
             j>0 and 'break_pose' in phrases[j-1],j+1<len(phrases) and 'break_pose' in phrases[j+1])
        v2.place(part,contact,rig,rot,origin)
        z[a:b]=part
        for k,v in contact.items():c[k][a:b]=v
        rot=rot*yaw
        origin=part[-1,10:13]*WORLD
        origin[1]=0.
    # Check all poses, even if the training window starts halfway through a phrase.
    row=v2.finish(plan,cfg,rig,pre,z,c,rot,origin,strict)
    row['labels'][0]['beat']=(round(start*length)+np.arange(n))*plan['bpm']/1800.
    if l or r<n:
        for k in ('motion','shadows'):row[k]=row[k][:,l:r].copy()
        row['contacts']={k:v[:,l:r].copy() for k,v in row['contacts'].items()}
        row['labels']=[{k:v[l:r].copy() for k,v in row['labels'][0].items()}]
    return row

def generate(seed,index,frames=240,mode='kpop',heldout=False,tries=32,rejects=None,
             *,bpm=None,eights=None,forces=None,breaks=None,cfg=None,origin=None,first=0):
    if cfg is None:cfg=appearance(seed,index,heldout)
    if tries<1:raise ValueError('Invalid attempts')
    if cfg['body']=='02' and breaks:cfg=dict(cfg,body='04')
    for attempt in range(tries):
        plan=score(seed,index,mode,frames,bpm,eights,forces,attempt,breaks,first)
        if origin is not None:plan['origin']=list(origin)
        row=compile_plan(plan,cfg,False)
        qa=row['quality'][0]
        if qa['ok']:return row
        if rejects is not None:rejects.extend(qa['reasons'])
    raise RuntimeError(f'No admissible choreography for {seed}/{index} after {tries} attempts: {qa["reasons"]}')

def continuous(seed,style,bpm=120,eights=4,start=0,origin=(0.,0.,0.)):
    cfg=appearance(seed,0)
    for i in itertools.count(start):
        row=generate(seed,i,mode=style,bpm=bpm,eights=eights,cfg=cfg,origin=origin,first=i*eights)
        origin=row['end_pose']
        yield row
