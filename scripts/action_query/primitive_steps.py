"""Composed stance cycles, metres in rig space, degrees of right-handed yaw."""
import numpy as np

MOVING = ('walk','turn','arc')
OPS = ('stand','weight_shift','toe_tap','pivot','march','side_step',
       'step_forward','diagonal_tap','open_close','knee_lift')+MOVING
_SCALE = np.array([.105,.105,-.105])

def _quat(yaw):
    a=np.deg2rad(yaw)*.5
    z=np.zeros_like(a)
    return np.stack((z,-np.sin(a),z,np.cos(a)),1)

def _smooth(t):
    p=np.clip(t,0.,1.)
    return p*p*(3.-2.*p)

def _cycle(z,feet,op,b,d,r):
    n=len(z)
    t=np.linspace(0.,1.,n)
    # Turn angle and stride are capped by the duration of a four-phase step.
    u=b*min(1.,(n-1)/45.)
    yaw=np.zeros(n)
    root=np.zeros((n,3))
    root[:,1]=-.074
    if op=='weight_shift':
        root[:,0]=.101*d*b*np.sin(2*np.pi*t)*np.sin(np.pi*t)
        root[:,1]-=.027*b*np.sin(2*np.pi*t)**2
    elif op!='stand':
        root[:,1]-=.016*b*np.sin(2*np.pi*t)**2
    stride=u*r.uniform(.125,.167)
    degree=u*d*r.uniform(35,52)
    lift=b*r.uniform(.042,.063)
    transfer=np.zeros(n)
    travel=np.zeros_like(root)
    for s,k in ((1,53),(-1,80)):
        base=feet[s]
        start=base+np.array([.042*s,0.,0.])
        target=start.copy()
        angle=0.
        first=s==d
        # A step consists of move, plant, return, plant. Support switches
        # only at rest. The outside foot leads on side steps, then trails.
        windows=[]
        if op in ('toe_tap','diagonal_tap'):
            a=0. if first else .5
            windows=[(a,a+.215),(a+.285,a+.5)]
            target[2]+=stride*(1.15 if op=='toe_tap' else .70)
            if op=='diagonal_tap':
                target[0]+=s*.68*stride
                angle=s*9*u
        if op in ('march','knee_lift'):
            a=0. if first else .5
            windows=[(a,a+.5)]
        if op in ('side_step','step_forward','open_close','pivot'):
            windows=[(0.,.25),(.75,1.)] if first else [(.25,.5),(.5,.75)]
            if op=='pivot':
                angle=degree
                a=np.deg2rad(angle)
                target[0]=start[0]*np.cos(a)+start[2]*np.sin(a)
                target[2]=-start[0]*np.sin(a)+start[2]*np.cos(a)
            elif op=='side_step':target[0]+=d*stride
            elif op=='step_forward':target[2]+=stride
            elif op=='open_close':target[0]+=s*.7*stride
        blend=np.zeros(n)
        up=np.zeros(n)
        for i,(l,h) in enumerate(windows):
            # Reserve at least one full frame at a support change even on
            # the shortest odd/even step. Both ankles must never move at once.
            margin=max(.055,.56/((h-l)*(n-1)))
            p=np.clip(((t-l)/(h-l)-margin)/(1.-2.*margin),0,1)
            blend+=(-1)**i*_smooth(p)
            up+=np.sin(np.pi*p)**2
        if op in ('toe_tap','diagonal_tap'):
            # Keep weight on the opposite foot during the toe contact, too.
            transfer-=s*.084*b*np.sin(np.pi*np.clip((t-windows[0][0])*2,0,1))**2
        elif op in ('march','knee_lift'):
            transfer-=s*.088*b*up
        else:
            transfer-=s*.039*u*up
        if op=='pivot':yaw+=.5*angle*blend
        if op in ('side_step','step_forward','open_close'):
            travel+=.5*blend[:,None]*(target-start)
        pos=start+blend[:,None]*(target-start)
        pos[:,1]+=up*lift*min(1.,n/45.)
        if op in ('march','knee_lift'):
            pos[:,2]+=up*b*(.054 if op=='march' else .112)
            if op=='knee_lift':pos[:,1]+=.092*b*up
        z[:,k:k+3]=(pos-base)/_SCALE
        z[:,k+3:k+7]=_quat(s*12.+angle*blend)
    c=np.deg2rad(yaw)
    root+=travel
    root[:,0]+=transfer*np.cos(c)
    root[:,2]-=transfer*np.sin(c)
    z[:,10:13]=root/_SCALE
    for s,k in ((1,49),(-1,76)):
        z[:,k:k+4]=_quat(yaw+s*12.)
    return yaw

def _rotate(v,yaw):
    a=np.deg2rad(yaw)
    c,s=np.cos(a),np.sin(a)
    return np.stack((v[...,0]*c+v[...,2]*s,v[...,1],v[...,2]*c-v[...,0]*s),-1)

def _moving(z,heading,feet,group,center,angle):
    """Alternate planted ankles across a run of walk/turn/arc events."""
    plan=[]
    first=group[0][4]
    for i,j,op,b,d,r in group:
        u=b*min(1.,(j-i)/46.)
        stride=(d*r.uniform(.145,.195) if op=='walk' else .103 if op=='arc' else 0)*u
        bend=(0 if op=='walk' else d*(24 if op=='turn' else 14))*u
        for a,k,s in ((i,(i+j)//2,first),((i+j)//2,j,-first)):
            end=center+_rotate(np.array([0.,0.,stride]),angle+.5*bend)
            plan.append((a,k,s,center,angle,end,angle+bend,u))
            center,angle=end,angle+bend
    pads={s:foot+np.array([.042*s,0.,0.]) for s,foot in feet.items()}
    anchors={s:plan[0][3]+_rotate(x,plan[0][4]) for s,x in pads.items()}
    yaws={s:plan[0][4] for s in pads}
    for index,(a,k,lead,origin,prev,end,bearing,u) in enumerate(plan):
        start=index==0;stop=index==len(plan)-1
        # A landing is planted through the following swing. Aim for the
        # middle of that interval, avoiding a bilateral reset at every beat.
        closing=index>=len(plan)-2
        pose=plan[-1][5] if closing else .5*(end+plan[index+1][5])
        land=plan[-1][6] if closing else .5*(bearing+plan[index+1][6])
        target=pose+_rotate(pads[lead],land)
        t=np.linspace(0.,1.,k-a,endpoint=stop)
        progress=t**2*(2.-t) if start else t+t*t*(1.-t) if stop else t
        p=np.clip((t-.085)/.83,0.,1.)
        mix=_smooth(p);up=np.sin(np.pi*p)**2
        yaw=prev+progress*(bearing-prev)
        heading[a:k]=yaw
        shift=-lead*(.042+.028*u)*np.sin(np.pi*t)**2
        root=origin+progress[:,None]*(end-origin)
        root+=_rotate(np.stack([shift,-.074+.014*up,np.zeros_like(t)],1),yaw)
        z[a:k,10:13]=root/_SCALE
        for s,col in ((1,53),(-1,80)):
            loc=np.broadcast_to(anchors[s],(len(t),3)).copy()
            orient=np.full(len(t),yaws[s],dtype=float)
            if s==lead:
                loc+=mix[:,None]*(target-anchors[s])
                loc[:,1]+=(.025+.032*u)*up
                orient+=(land-yaws[s])*mix
            z[a:k,col:col+3]=(loc-feet[s])/_SCALE
            z[a:k,col-4:col]=_quat(yaw+s*12.)
            z[a:k,col+3:col+7]=_quat(orient+s*12.)
        anchors[lead]=target;yaws[lead]=land
    return center,angle

def apply(z,rig,events):
    """Write stance/IK tracks in place. Return unwrapped root heading in degrees."""
    if z.ndim!=2 or z.shape[1]!=87 or z.dtype.kind!='f':
        raise ValueError('Expected float [n,87]')
    feet={1:rig.orig['LFoot'],-1:rig.orig['RFoot']}
    heading=np.empty(len(z))
    cycles=[]
    offset=0
    for event in events:
        op=event['op'];a=event['start'];b=event['end'];n=event['cycles']
        d=event['direction'];strength=float(event['strength'])
        if op not in OPS or d not in (-1,1) or not .35<=strength<=1. or n not in (1,2):
            raise ValueError(event)
        if a!=offset or b>len(z) or (b-a)<32*n:
            raise ValueError('Expected consecutive events with >=32 frames per cycle')
        rng=np.random.default_rng(event['seed'])
        cuts=np.linspace(a,b,n+1,dtype=int)
        for i,j in zip(cuts[:-1],cuts[1:]):
            cycles.append((i,j,op,strength,d,rng))
        offset=b
    if offset!=len(z):raise ValueError('Events do not span the sequence')
    center=np.zeros(3);angle=0.;index=0
    while index<len(cycles):
        i,j,op,strength,d,rng=cycles[index]
        if op in MOVING:
            last=index+1
            while last<len(cycles) and cycles[last][2] in MOVING:last+=1
            center,angle=_moving(z,heading,feet,cycles[index:last],center,angle)
            index=last
            continue
        segment=z[i:j]
        heading[i:j]=angle+_cycle(segment,feet,op,strength,d,rng)
        if angle or center.any():
            segment[:,10:13]=(center+_rotate(segment[:,10:13]*_SCALE,angle))/_SCALE
            for s,k in ((1,53),(-1,80)):
                pos=feet[s]+segment[:,k:k+3]*_SCALE
                segment[:,k:k+3]=(center+_rotate(pos,angle)-feet[s])/_SCALE
                for col in (k-4,k+3):
                    yaw=-2*np.rad2deg(np.arctan2(segment[:,col+1],segment[:,col+3]))
                    segment[:,col:col+4]=_quat(yaw+angle)
        index+=1
    return heading

def _review():
    from roll8_data import Tilt,Renderer,g,cv2,render
    import json,subprocess
    dst=g.out.parent/'primitives'/'steps';dst.mkdir(parents=True,exist_ok=True)
    ren=Renderer(indoor=True)
    rng=np.random.default_rng(86427)
    def event(op,a,b,sign=1,cycles=1,power=1.):
        return dict(op=op,start=a,end=b,direction=sign,cycles=cycles,strength=power,seed=int(rng.integers(10**8)))
    class Preview(Tilt):
        uses_rig=True
        def edit(self,z,rig):
            heading=apply(z,rig,self.events)
            for col in (49,76):
                world=-2*np.rad2deg(np.arctan2(z[:,col+1],z[:,col+3]))
                z[:,col:col+4]=_quat(world-heading)
            for col in (13,17):
                z[:,col:col+4]=_quat(heading)
            self.target=np.zeros(len(z))
    rows=[];plans=[];targets=[]
    video=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x384','-r','30','-i','-','-an','-vcodec','libx264','-preset','veryfast','-crf','16','-threads','2','-pix_fmt','yuv420p',str(dst/'sample.mp4')],stdin=subprocess.PIPE)
    try:
        for j,op in enumerate(OPS+('stream',)):
            a=Preview(j,1);a.bottom=384
            a.events=[event(op,0,120,1,2),event(OPS[(j+3)%len(OPS)],120,240,-1,2)]
            if op=='stream':
                a.events=[event(k,48*i,48*i+48,1 if i!=4 else -1,1,.78) for i,k in enumerate(('walk','turn','arc','toe_tap','walk'))]
            rgb,_,_=render(ren,17000+j,roll=a)
            video.stdin.write(rgb[:240 if op=='stream' else 120].tobytes())
            plans.append(a.events)
            row=[]
            for t in (0,8,15,28,40,52,138,169):
                img=cv2.resize(rgb[t],(111,190))[:,:,::-1].copy()
                cv2.putText(img,str(j)+'.'+str(t),(4,16),0,.41,(20,245,245),1,cv2.LINE_AA)
                row.append(img)
            rows.append(np.hstack(row))
        cv2.imwrite(str(dst/'samples.jpg'),np.vstack(rows))
        video.stdin.close();assert video.wait()==0
        for j in range(144):
            rig,_=ren.load(['01','03','05','07','08','09'][j%6])
            ev=[];a=0
            for op in rng.permutation(OPS):
                n=int(rng.integers(1,3));b=a+n*int(rng.integers(32,81))+j%2
                ev.append(event(str(op),a,b,int(rng.choice([-1,1])),n,float(rng.uniform(.35,1))))
                a=b
            z=np.zeros((a,87),'f');yaw=apply(z,rig,ev)
            assert np.isfinite(z).all() and np.isfinite(yaw).all()
            for prev,cur in zip(ev,ev[1:]):
                if prev['op'] in MOVING and cur['op'] in MOVING:continue
                np.testing.assert_allclose(z[prev['end']-1],z[cur['start']],atol=1e-6)
            feet=np.stack([z[:,k:k+3]*_SCALE for k in (53,80)],axis=1)
            assert np.abs(feet[:,:,1].min(1)).max()<1e-6
            speed=np.linalg.norm(np.diff(feet,axis=0),axis=-1)
            assert speed.min(1).max()<1e-6
            targets.append([len(z),np.abs(yaw).max(),np.abs(np.diff(yaw)).max(),speed.max()])
        stats=dict(events=len(targets)*len(OPS),frames=int(np.sum(targets,0)[0]),maxima=np.max(targets,0).tolist(),plans=plans)
        (dst/'review.json').write_text(json.dumps(stats,indent=2))
        print(stats['frames'],stats['maxima'])
    finally:
        ren.close()
        if video.poll() is None:video.stdin.close();video.wait()

if __name__=='__main__':_review()
