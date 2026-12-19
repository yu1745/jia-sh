"""Compose travelling, planted, airborne and floor-supported motion in one world."""
import numpy as np
import itertools
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
import primitive_stream as v1
from primitive_stream import event, rand, WORLD, FLIP
import primitive_arms as arms
import primitive_steps as steps
import primitive_jump as jump
import primitive_floor as floor
import primitive_contacts as gate
from primitive_skin import calibration, clearance

MODES=tuple(steps.OPS)+('dance',)+jump.OPS+tuple(floor.PATHS)+('floor',)
QUATS=(13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83)

def shortest(op):
    if op in floor.PATHS:
        path=floor.PATHS[op]
        return max(90,1+sum(floor.minimum(a,b) for a,b in zip(path,path[1:])))
    if op not in MODES:raise ValueError(f'Unknown phrase {op}')
    return 125 if op=='floor' else 90

def floor_walk(n,r):
    # Draw a path on the support graph. Reserve enough time to get up from
    # every intermediate state. Repetition and reversals are both admissible.
    path=['stand','half','kneel']
    left=n-1-50
    while left>=36+50:
        options=[['sit','kneel'],['kneel'],['half','kneel']]
        if left>=114:
            route=['table']
            for _ in range(int(r.integers(0,6))):
                choices=[b for a,b in floor.EDGES if a==route[-1]]
                choices+=[a for a,b in floor.EDGES if b==route[-1] and a!='kneel']
                key=str(r.choice(choices))
                proposal=route+[key]
                if key!='table':proposal+=['table']
                if 108+sum(floor.minimum(a,b) for a,b in zip(proposal,proposal[1:]))<=left:
                    route.append(key)
            if route[-1]!='table':route.append('table')
            if len(route)==1:route.append('table')
            options.extend([route+['kneel']]*3)
        choice=options[int(r.integers(len(options)))]
        cost=sum(floor.minimum(a,b) for a,b in zip(['kneel']+choice,choice))
        if left<cost+50:break
        path+=choice
        left-=cost
        if r.random()<.30:break
    return path+['half','stand']

def partition(mode,frames,r):
    if mode=='mixed':
        ops=[]
        left=frames
        while left>=90:
            bank=['dance','walk','turn','arc']+list(jump.OPS)
            if left>=125:bank+=['floor']*5
            if left>=205:bank+=['rock']*2
            op=str(r.choice(bank))
            ops.append(op)
            left-=shortest(op)+int(r.integers(6,54))
            if left<170 and r.random()<.42:break
    else:
        ops=mode.split(',')
    lengths=np.array([shortest(op) for op in ops],int)
    extra=frames-int(lengths.sum())
    if not ops or extra<0:raise ValueError(f'Need at least {max(90,int(lengths.sum()))} frames')
    weights=lengths*r.uniform(.8,1.3,len(ops))
    lengths+=r.multinomial(extra,weights/weights.sum())
    return zip(ops,map(int,lengths))

def gestures(op,n,r,seed):
    if op=='jumping_jack':
        ticks=np.linspace(0,n,max(1,n//98)*2+1,dtype=int)
        centers=(ticks[1:]+ticks[:-1])//2
        ends=np.r_[0,centers,n]
        return [event('overhead' if i%2 else 'rest',a,b,seed=seed+i)
                for i,(a,b) in enumerate(zip(ends,ends[1:]))]
    if op in jump.OPS:
        swing=rand(seed,'jump-arms')
        style=str(swing.choice(['swing','swing','open','curl','reach','rest']))
        return [event(style,0,n,cycles=2*max(1,n//98),direction=-1,
                      strength=swing.uniform(.38,.93),seed=seed)]
    # Only use a free gesture when its hand is not about to bear weight.
    op=str(r.choice(['open','swing','curl','wave','reach','overhead']))
    return [event('rest',0,18),event(op,18,n-18,cycles=max(1,n//100),
            direction=r.choice([-1,1]),strength=r.uniform(.5,1.),seed=seed),event('rest',n-18,n)]

def score(seed,index,frames,mode='mixed',attempt=0):
    frames=int(frames)
    r=rand(seed,index,attempt,mode,'support-v2')
    plan=dict(version=2,seed=int(seed),index=int(index),fps=30,frames=frames,
              mode=mode,attempt=int(attempt),phrases=[])
    t=0
    for op,n in partition(mode,frames,r):
        key=int(r.integers(2**31))
        p=event(op,t,t+n,strength=r.uniform(.40,1),direction=r.choice([-1,1]),seed=key)
        if op in floor.PATHS or op=='floor':
            path=floor_walk(n,r) if op=='floor' else floor.PATHS[op]
            if op=='tripod' and p['direction']<0:
                path=[{'reach_L':'reach_R','open_R':'open_L'}.get(k,k) for k in path]
            p.update(knots=floor.itinerary(path,n,r),width=float(r.uniform(.115,.151)),
                     stride=float(r.uniform(.34,.405)),palms=float(r.uniform(.18,.232)),
                     cycles=int(r.integers(1,max(3,n//68))))
        elif op not in jump.OPS:
            forces=None
            if op!='dance':
                lengths=np.linspace(0,n,max(1,n//58)+1,dtype=int)
                forces={'steps':[event(op,a,b,strength=p['strength'],direction=p['direction'],seed=key+i)
                                 for i,(a,b) in enumerate(zip(lengths,lengths[1:]))]}
            p['score']=v1.score(key,0,n,forces=forces)
        if 'score' not in p:
            roll=rand(key,'roll')
            p['roll']=dict(degrees=float(roll.uniform(0,10)),cycles=int(roll.integers(1,max(3,n//48))),
                           phase=float(roll.uniform(-np.pi,np.pi)))
            p['arms']={s:gestures(op,n,r,key+j) for j,s in enumerate('LR')}
            if any(k=='table' for _,k in p.get('knots',[])):
                # Hold a known approach pose through both reach ramps.
                p['arms']={s:[event('rest',0,n)] for s in 'LR'}
        plan['phrases'].append(p)
        t+=n
    return plan

def neutral(n,rig):
    z=np.zeros((n,87),'f')
    for k in QUATS:z[:,k+3]=1
    for s in 'LR':arms.apply(z,rig,s,[event('rest',0,n)])
    return z

def edge_mix(z,base,weight,columns):
    for k in columns:
        a=Rotation.from_quat(base[:,k:k+4]*FLIP)
        b=Rotation.from_quat(z[:,k:k+4]*FLIP)
        rel=(a.inv()*b).as_rotvec()*weight[:,None]
        z[:,k:k+4]=(a*Rotation.from_rotvec(rel)).as_quat()*FLIP

def transfer(z,rig,edge):
    # Shift the pelvis towards the loaded foot before and during a step.
    # Do not translate either foot. Both IK chains are solved again afterwards.
    single=(z[:,54]<1e-6)^(z[:,81]<1e-6)
    if not single.any():return
    points,_=gate._points(z,rig)
    foot=np.where((z[:,54]<1e-6)[:,None],points['LFoot'],points['RFoot'])
    delta=(foot-gate.center(points))[:,[0,2]]
    distance=np.linalg.norm(delta,axis=1)
    amount=np.clip((distance-.126)*1.13,0,.135)*single
    motion=delta*(amount/np.maximum(distance,1.e-6))[:,None]
    shift=gaussian_filter1d(motion,2.1,axis=0)*floor.smooth(edge*4)[:,None]
    z[:,[10,12]]+=shift/WORLD[[0,2]]
    y=z[:,11].copy()
    v1.support_limit(z,rig)
    z[:,11]=y+floor.smooth(edge*4)*(z[:,11]-y)

def compile_phrase(p,rig,cal,pre,body):
    n=p['end']-p['start']
    op=p['op']
    if n<shortest(op) or not .35<=p['strength']<=1 or p['direction'] not in (-1,1):
        raise ValueError(f'Invalid phrase {op}')
    base=neutral(n,rig)
    edge=floor.smooth(np.minimum(np.arange(n),np.arange(n)[::-1])/16.)
    if op in jump.OPS or op in floor.PATHS or op=='floor':
        z=base.copy()
        for s in 'LR':arms.apply(z,rig,s,p['arms'][s])
        edge_mix(z,base,edge,(33,37,41,45,60,64,68,72))
        if op not in jump.OPS:
            # Fit one support height for the *whole* phrase. Re-solving both
            # chains keeps all planted toes, knees and wrists stationary.
            raw=z.copy()
            for attempt in range(3):
                z[:]=raw
                contact=floor.solve(z,rig,p,cal)
                mesh=clearance(body,pre@rig.matrices(z))
                low=min(mesh[k].min() for k in ('LCalf','RCalf'))
                if -.001<low<.003:break
                dy=float(np.clip(.001-low,.016-cal['knee'],.092-cal['knee']))
                if abs(dy)<.00025:break
                cal=dict(cal,knee=cal['knee']+dy,table_pitch=cal['table_pitch']+225*dy)
            return z,contact,Rotation.identity()
        air=jump.apply(z,rig,op,p['strength'],p['direction'],p['seed'],stance=cal['stance'])
        tilt=floor.roll_curve(p,n)*edge*.78
        z[:,13:17]=Rotation.from_euler('z',tilt[:,None],degrees=True).as_quat()*FLIP
        for k in (49,76):
            z[:,k:k+4]=(Rotation.from_quat(z[:,13:17]*FLIP).inv()*
                        Rotation.from_quat(z[:,k:k+4]*FLIP)).as_quat()*FLIP
        pitch=108*np.maximum(0,-.074-.105*z[:,11])
        z[:,17:21]=Rotation.from_euler('x',pitch[:,None],degrees=True).as_quat()*FLIP
        end=Rotation.identity()
    else:
        if p['score']['frames']!=n:raise ValueError('Nested score length mismatch')
        z,correction=v1.compile_score(p['score'],rig)
        heading=steps.apply(base,rig,p['score']['tracks']['steps'])
        base[:,11]=cal['stance']/.105
        rot=Rotation.from_euler('y',heading[:,None],degrees=True)
        for k in (13,17):base[:,k:k+4]=rot.as_quat()*FLIP
        for k in (49,76):
            base[:,k:k+4]=(rot.inv()*Rotation.from_quat(base[:,k:k+4]*FLIP)).as_quat()*FLIP
        edge_mix(z,base,edge,(13,17,21,25,29,33,37,41,45,49,60,64,68,72,76))
        z[:,10:13]=base[:,10:13]+edge[:,None]*(z[:,10:13]-base[:,10:13])
        transfer(z,rig,edge)
        air=np.zeros(n,bool)
        end=rot[-1]
    c={'air':air}
    for s,k in [('L',53),('R',80)]:
        active=(z[:,k+1]<1e-6)&~air
        z[:,k+1]+=cal['sole']/.105
        c[s+'Foot']=np.where(active[:,None],rig.orig[s+'Foot']+z[:,k:k+3]*WORLD,np.nan)
    z[:,11]+=cal['sole']/.105
    return z,c,end

def place(z,c,rig,rot,origin):
    # Carry heading and translation across phrases, including the ankle goals.
    for k,key in [(10,'Pelvis'),(53,'LFoot'),(80,'RFoot')]:
        pivot=rig.orig[key]
        xyz=pivot+z[:,k:k+3]*WORLD
        z[:,k:k+3]=(origin+rot.apply(xyz)-pivot)/WORLD
    for k in (13,17,56,83):
        z[:,k:k+4]=(rot*Rotation.from_quat(z[:,k:k+4]*FLIP)).as_quat()*FLIP
    for key in gate.JOINTS:
        if key in c:c[key]=origin+rot.apply(c[key])

def compile_plan(plan,cfg,strict=True):
    if plan['version']!=2 or plan['fps']!=30 or not plan['phrases']:raise ValueError('Invalid support score')
    n=plan['frames']
    rig,pre=v1.scale_rig(v1.skeleton(cfg['body']),*cfg['factors'])
    cal=calibration(cfg,rig)
    z=np.empty((n,87),'f')
    c={k:np.full((n,3),np.nan) for k in gate.JOINTS}
    c['air']=np.zeros(n,bool)
    cursor=0
    x,z0,yaw=plan.get('origin',[0.,0.,0.])
    if not np.isfinite([x,z0,yaw]).all():raise ValueError('Invalid world transform')
    rot=Rotation.from_euler('y',yaw,degrees=True)
    origin=np.array([x,0.,z0])
    for p in plan['phrases']:
        i,j=p['start'],p['end']
        if i!=cursor or j>n:raise ValueError('Invalid phrase order')
        part,contact,turn=compile_phrase(p,rig,cal,pre,cfg['body'])
        place(part,contact,rig,rot,origin)
        z[i:j]=part
        for k,v in contact.items():c[k][i:j]=v
        rot=rot*turn
        origin=part[-1,10:13]*WORLD
        origin[1]=0.
        cursor=j
    if cursor!=n:raise ValueError('Incomplete phrase list')
    return finish(plan,cfg,rig,pre,z,c,rot,origin,strict)

def finish(plan,cfg,rig,pre,z,c,rot,origin,strict=True):
    """Run the same post-IK and skin checks for contact scores and dance scores."""
    n=len(z)
    for k in QUATS:
        q=z[:,k:k+4]
        q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
    qa=gate.inspect(z,rig,c)
    pts,_=gate._points(z,rig)
    gaps=clearance(cfg['body'],pre@rig.matrices(z))
    qa['surface_min_m']=float(gaps['any'].min())
    qa['surface_contact_max_m']={}
    qa['surface_air_min_m']=float(gaps['any'][c['air']].min()) if c['air'].any() else None
    if qa['surface_min_m']<-.015:qa['reasons'].append('surface_penetration')
    for key in gate.JOINTS:
        active=np.isfinite(c[key][:,0])
        if not active.any():continue
        hi=float(gaps[key][active].max())
        qa['surface_contact_max_m'][key]=hi
        if hi>.034:qa['reasons'].append('surface_gap_'+key)
    if np.any(gaps['any'][c['air']]<=0):qa['reasons'].append('failed_liftoff')
    if qa.get('ik_error_max_m',0)>.012:qa['reasons'].append('anchor_miss')
    if qa.get('joint_max_deg_frame',0)>35:qa['reasons'].append('abrupt_joint')
    if 'arm_inside_torso' in qa['warnings']:qa['reasons'].append('uncertain_arm_clearance')
    if 'arm_inside_thigh' in qa['warnings']:qa['reasons'].append('uncertain_thigh_clearance')
    qa['ok']=not qa['reasons']
    if strict and not qa['ok']:raise ValueError(qa['reasons'])
    shadows=np.zeros((1,n,4,4),'f')
    for i,k in enumerate(gate.JOINTS[2:]):
        shadows[0,:,i,:3]=pts[k]
        shadows[0,:,i,1]=np.maximum(0,gaps[k])
    labels=v1.measure(rig,z)
    labels['knees']=np.stack([pts[s+'Calf'] for s in 'LR'],1)
    labels['head']=pts['Head']
    front=rot.apply([0,0,1])
    end_pose=[float(origin[0]),float(origin[2]),float(np.degrees(np.arctan2(front[0],front[2])))]
    return dict(plan=plan,appearance=cfg,quality=[qa],motion=z[None],labels=[labels],
                contacts={k:v[None] for k,v in c.items()},shadows=shadows,end_pose=end_pose)

def generate(seed,index,frames=240,mode='mixed',heldout=False,tries=32,rejects=None,*,cfg=None,origin=None):
    if tries<1:raise ValueError('Expected at least one generation attempt')
    if cfg is None:cfg=v1.appearance(seed,index,heldout)
    for attempt in range(tries):
        plan=score(seed,index,frames,mode,attempt)
        if origin is not None:plan['origin']=list(origin)
        # 02's rigid hem folds through the floor. Keep it for standing/flight tests.
        if cfg['body']=='02' and any('knots' in p for p in plan['phrases']):
            cfg=dict(cfg,body='04')
        row=compile_plan(plan,cfg,strict=False)
        qa=row['quality'][0]
        if qa['ok']:return row
        if rejects is not None:rejects.extend(qa['reasons'])
    raise RuntimeError(f'No admissible {mode} score for {seed}/{index} after {tries} attempts: {qa["reasons"]}')

def continuous(seed,frames=240,mode='mixed',*,start=0,origin=(0.,0.,0.),heldout=False):
    """Open-ended motion on one actor. Resume with the last end_pose and next index."""
    cfg=v1.appearance(seed,0,heldout)
    if cfg['body']=='02':cfg=dict(cfg,body='04')
    for i in itertools.count(start):
        row=generate(seed,i,frames,mode,cfg=cfg,origin=origin)
        origin=row['end_pose']
        yield row
