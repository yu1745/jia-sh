"""Ground hand contact for Rocketbox. Plan wrists 45 mm above ground.

At full contact use 65-95 percent of shoulder-wrist reach. Plan the wrist
near or slightly forward of its shoulder, laterally separated. +Y up, +Z
forward. Both clavicles stay as authored. Use smooth weight ramps.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d,gaussian_filter1d

WRIST_HEIGHT=.045
_FLIP=np.array([-1.,-1.,1.,1.])

def _norm(x):
    return np.linalg.norm(x,axis=-1,keepdims=True)

def _unit(x):
    return x/np.maximum(_norm(x),1e-10)

def _arc(a,b):
    a,b=np.broadcast_arrays(np.atleast_2d(_unit(a)),np.atleast_2d(_unit(b)))
    q=np.c_[np.cross(a,b),1+(a*b).sum(-1)]
    bad=q[:,3]<1.e-10
    if bad.any():
        v=a[bad]
        q[bad]=np.c_[np.cross(v,np.eye(3)[np.argmin(np.abs(v),axis=1)]),np.zeros(len(v))]
    return Rotation.from_quat(q)

def _blend(a,b,w):
    """Local geodesic blend with hemisphere continuity through pi."""
    q=(a.inv()*b).as_quat()
    starts=np.r_[0,np.flatnonzero((w[:-1]==0)&(w[1:]>0))+1,len(w)]
    for i,j in zip(starts[:-1],starts[1:]):
        v=q[i:j]
        if v[0,3]<0:v[0]*=-1
        if len(v)>1:
            v[1:]*=np.cumprod(np.where((v[1:]*v[:-1]).sum(1)<0,-1.,1.))[:,None]
    h=np.arctan2(_norm(q[:,:3]),q[:,3:])*w[:,None]
    return a*Rotation.from_quat(np.c_[_unit(q[:,:3])*np.sin(h),np.cos(h)])

def _palm(rig,side,s):
    # Bind-world middle-finger ray and the index-to-pinky line span the palm.
    h=rig.orig[side+'Hand']
    f=_unit(rig.orig[side+'Finger22']-h)
    normal=_unit(np.cross(f,s*(rig.orig[side+'Finger4']-rig.orig[side+'Finger1'])))
    bind=Rotation.from_matrix(np.stack([np.cross(normal,f),normal,f]))
    # Thumb hangs slightly lower than the palm in this closed bind pose.
    return Rotation.from_euler('xz',[-.7,-9*s],degrees=True)*bind

def _position(rig,mats,key):
    idx=next(idx for j,idx in rig.joint_ids.items() if rig.names[j]==key)
    return mats[:,idx,:3,:3]@rig.orig[key]+mats[:,idx,:3,3]

def solve(z,rig,side,targets,weight):
    """In-place two-link IK, exact at full weight for reachable wrists.

    A contact trajectory should start from a compatible reach pose. No root
    motion, clavicle or opposite arm channels are modified. Unreachable goals
    are saturated on the reach sphere along the intended direction.
    """
    s,k={'L':(1,33),'R':(-1,60)}[side]
    targets=np.asarray(targets,float)
    w=np.asarray(weight,float)
    if targets.shape!=(len(z),3) or w.shape!=(len(z),) or not np.isfinite(w).all() or np.any((w<0)|(w>1)):
        raise ValueError('Expected [n,3] targets and [n] weights in [0,1]')
    active=w>0
    if not active.any():return
    if not np.isfinite(targets[active]).all():raise ValueError('Non-finite contact')
    mats=rig.matrices(z).transpose(0,1,3,2)
    shoulder=_position(rig,mats,side+'UpperArm')
    vec=np.where(active[:,None],targets-shoulder,[0.,-1.,0.])
    ray=_unit(vec)
    ray[_norm(vec)[:,0]<1e-8]=[0.,-1.,0.]
    u=rig.orig[side+'Forearm']-rig.orig[side+'UpperArm']
    v=rig.orig[side+'Hand']-rig.orig[side+'Forearm']
    a,b=_norm(u).item(),_norm(v).item()
    d=np.clip(_norm(vec),abs(a-b)+1e-7,a+b)
    along=(a*a-b*b+d*d)/(2*d)
    pole=np.array([.77*s,0.,-1.])
    ortho=pole-ray*(ray@pole)[:,None]
    alt=np.cross(ray,[0.,1.,0.])
    bend=_unit(np.where(_norm(ortho)>1.e-6,ortho,alt))
    upper=ray*along+bend*np.sqrt(np.maximum(0.,a*a-along*along))
    lower=ray*d-upper
    rest=np.array([s*.814,-.581,0.])
    # Parallel-transport the palm frame to the forearm and upper arm. This
    # keeps the elbow a plain fold, avoiding arbitrary axial twist.
    palm=_palm(rig,side,s)
    hand=palm*_arc(v,rest).inv()
    fore=_arc(hand.apply(rest),lower)*hand
    arm=_arc(lower,upper)*fore
    def rot(col):return Rotation.from_quat(z[:,col:col+4]*_FLIP)
    sh=rot(17)*rot(21)*rot(k)
    blended=[]
    for col,dst in [(k+4,sh.inv()*arm),(k+8,arm.inv()*fore),(k+12,fore.inv()*hand)]:
        blended.append(_blend(rot(col),dst,w))
    # Rotation-only interpolation can swing the fingertips below ground
    # between two valid end poses. Raise the intermediate wrist by folding
    # both links in their current plane, preserving world palm orientation.
    mid=active&(w<1)
    if mid.any():
        up=sh*blended[0]
        lo=up*blended[1]
        end=lo*blended[2]
        elbow=up.apply(_unit(rest))*a
        wrist=elbow+lo.apply(_unit(rest))*b
        relative=(end*hand.inv()).as_matrix()[:,1,:]
        # A conservative palm envelope in the ground-contact frame.
        height=.046*np.abs(relative[:,1])+.065*np.abs(relative[:,0])+.19*np.maximum(0,-relative[:,2])
        deficit=np.where(mid,np.maximum(0.,height-wrist[:,1]-shoulder[:,1]),0.)
        deficit=gaussian_filter1d(maximum_filter1d(deficit,7),1.6)
        lifted=wrist.copy()
        lifted[:,1]+=np.where(mid,np.minimum(deficit,np.minimum(.55*w,.85*(1-w))),0.)
        length=np.clip(_norm(lifted),abs(a-b)+1e-6,a+b)
        aim=_unit(lifted)
        prev=_unit(wrist)
        pole_now=elbow-prev*(elbow*prev).sum(1,keepdims=True)
        lateral=_unit(_arc(prev,aim).apply(np.where(_norm(pole_now)>1.e-6,pole_now,bend)))
        along=(a*a+length*length-b*b)/(2*length)
        corrected=aim*along+lateral*np.sqrt(np.maximum(0.,a*a-along*along))
        arm2=_arc(elbow,corrected)*up
        fore2=_arc(wrist-elbow,aim*length-corrected)*lo
        adjusted=(sh.inv()*arm2,arm2.inv()*fore2,fore2.inv()*end)
        for i in range(3):
            change=mid&(deficit>0)
            blended[i][change]=adjusted[i][change]
    for col,dst in zip([k+4,k+8,k+12],blended):
        q=dst.as_quat()*_FLIP
        z[active,col:col+4]=q[active]

def _example(rig):
    from roll8_data import g
    import primitive_arms
    o=rig.orig
    z=np.tile(g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0],(240,1))
    t=np.arange(len(z))
    def rot(k,axis,d):z[:,k:k+4]=Rotation.from_euler(axis,np.broadcast_to(d,(240,))[:,None],degrees=True).as_quat()*_FLIP
    z[:,11]=(.454-o['Pelvis'][1]+.018*np.sin(t*.09))/.105
    z[:,12]=.21/.105
    rot(13,'x',89);rot(17,'x',100+6*np.sin(t*.07));rot(25,'x',-35)
    for side,k in [('L',53),('R',80)]:
        z[:,k+1]=(.151-o[side+'Foot'][1])/.105
        z[:,k+2]=(.61+o[side+'Foot'][2])/.105
        rot(k+3,'x',80)
        primitive_arms.apply(z,rig,side,[dict(start=0,end=len(z),cycles=1,op='open',direction=1,strength=.5,seed=12)])
    return z

def _floor(rig,mats,pre,side):
    # Evaluate actual skinned vertices that are predominantly hand or fingers.
    A=rig.data['meshes'][0]['primitives'][0]['attributes']
    xyz=rig.access(A['POSITION'])
    js=rig.access(A['JOINTS_0']);ws=rig.access(A['WEIGHTS_0'])
    ids=[k for j,k in rig.joint_ids.items() if rig.names[j].startswith(side+'Finger') or rig.names[j]==side+'Hand']
    choose=(np.isin(js,ids)*ws).sum(1)>.55
    js,ws,xyz=js[choose],ws[choose],xyz[choose]
    ws=ws/ws.sum(1,keepdims=True)
    xyz=np.c_[xyz,np.ones(len(xyz))]
    skin=(pre@mats)[:,:,:,1]
    v=np.einsum('ntjk,tj,tk->nt',skin[:,js],ws,xyz)
    return v.min(1)

def _audit():
    from roll8_data import g,Renderer,cv2
    from natural import scale_rig
    from four_data import recipes
    import json
    folder=g.root/'artifacts/action_query/primitives_v2/hand'
    folder.mkdir(parents=True,exist_ok=True)
    rows=[];pics=[]
    ren=Renderer(indoor=True)
    try:
        for i,body in enumerate(['01','02','03','04','05','07','08','09']):
            orig,items=ren.load(body)
            rig,pre=scale_rig(orig,*np.random.default_rng(i).uniform([.91,.94,.9],[1.09,1.06,1.10]))
            z=_example(rig);old=z.copy()
            t=np.arange(240)
            w=np.clip((np.minimum(t,239-t)-10)/40,0.,1.);w=w*w*(3-2*w)
            start=rig.matrices(z).transpose(0,1,3,2)
            for side,s,k in [('L',1,33),('R',-1,60)]:
                sh=_position(rig,start,side+'UpperArm')
                goal=np.tile([s*.22,WRIST_HEIGHT,.32],(240,1))
                solve(z,rig,side,goal,w)
                assert np.array_equal(old[w==0],z[w==0])
                m=rig.matrices(z)
                wr=_position(rig,m.transpose(0,1,3,2),side+'Hand')
                low=_floor(rig,m,pre,side)
                full=w==1
                q=z[:,k:k+16].reshape(-1,4,4)
                vel=np.degrees(2*np.arccos(np.clip(np.abs((q[1:]*q[:-1]).sum(2)),0,1)))
                reach=sum(np.linalg.norm(rig.orig[side+a]-rig.orig[side+b]) for a,b in [('UpperArm','Forearm'),('Forearm','Hand')])
                rows.append(dict(body=body,side=side,reach=float(_norm(goal-sh).max()/reach),
                                 error=float(_norm(wr[full]-goal[full]).max()),minimum=float(low[full].min()),
                                 transition=float(low.min()),angular_step=float(vel.max())))
            if body in ('01','03','08','09'):
                rig.matrices=lambda data,m=rig.matrices,p=pre:p@m(data)
                ren.cache[body]=(rig,items)
                row=[]
                try:
                    for theta in [0.,1.17]:
                        cfg=dict(recipes[1238],aim=.38,height=.38,distance=2.65,theta=theta,fov=41.,
                                 seed=850+i,wear=body,offset=0.,black=False,pants=0.,sleeve=0.,tint=16777215)
                        rgb=ren.render(cfg,data=z,stride=4)
                        row.extend([rgb[j,63:315,:,::-1] for j in (8,20)])
                finally:ren.cache[body]=(orig,items)
                pics.append(np.hstack(row))
    finally:ren.close()
    (folder/'metrics.json').write_text(json.dumps(rows,indent=2))
    cv2.imwrite(str(folder/'sample.jpg'),np.vstack(pics))
    print({k:[min(v[k] for v in rows),max(v[k] for v in rows)] for k in rows[0] if k not in ('body','side')})

if __name__=='__main__':_audit()
