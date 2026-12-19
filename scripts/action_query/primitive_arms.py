"""Independent chest-local arm tracks for the Rocketbox 87-channel rig.

Angles below are in degrees. Elevation goes from down to overhead, azimuth
from outward to forward. Each track writes only its own four quaternions.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

OPS = ('rest','reach','waist_sweep','overhead','open','swing','akimbo',
       'push','curl','wave','punch','cross_chest','salute','circle')

def _event(e):
    n=e['end']-e['start']
    u=(np.arange(n)+.5)/n
    r=np.random.default_rng(e['seed'])
    p=2*np.pi*u*e['cycles']
    a=e['direction']*np.sin(p)
    b=e['direction']*np.cos(p)
    t=(1-b)/2
    f=e['strength']
    op=e['op']
    # Upper and lower arm elevation/azimuth, then local wrist flexion.
    if op=='rest': return np.tile([11.,10.,11.,51.,0.],(n,1))
    if op=='reach': q=(58+24*t,72+8*a,69+21*t,87+7*a,4*a)
    elif op=='waist_sweep': q=(27+6*a,68+17*b,36+6*a,108+35*b,6*a)
    elif op=='overhead': q=(136+28*t,19+12*a,154+19*t,41+9*b,9*a)
    elif op=='open': q=(83+14*a,15+12*b,89+20*a,25+14*b,5*a)
    elif op=='swing': q=(29+8*b,73*a,40+11*b,58*a+12,7*b)
    elif op=='akimbo': q=(44+5*a,7+5*b,47+4*b,148+6*a,9*a)
    elif op=='push': q=(38+42*t,48+30*t,116-25*t,94+7*a,15*t)
    elif op=='curl': q=(21+5*b,30+11*a,42+95*t,99+6*b,9*a)
    elif op=='wave': q=(82+9*b,26+7*a,148+25*a,43+15*b,24*a)
    elif op=='punch':
        thrust=t**2
        q=(34+53*thrust,54+32*thrust,120-32*thrust,99+6*a,0.)
    elif op=='cross_chest': q=(55+10*a,78+12*b,86+12*a,135+12*b,6*b)
    elif op=='salute': q=(84+8*a,46+6*b,136+7*b,144+11*a,8*a)
    elif op=='circle': q=(84+51*a,47+29*b,97+53*a,56+25*b,12*b)
    else: raise ValueError(f'unknown arm primitive {op}')
    x=np.stack(np.broadcast_arrays(*q),axis=1).astype(float)
    # Keep reach direction at lower intensities; lower the elbow and wrist.
    amount=.37+.63*f if op not in ('wave','salute','overhead') else .68+.32*f
    x[:,(0,2)]=11+(x[:,(0,2)]-11)*amount
    x[:,(1,3)]+=r.uniform(-4,4)
    x[:,4]*=f
    return x

def _unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-10)

def _align(v,w):
    v,w=np.broadcast_arrays(_unit(v),_unit(w))
    return Rotation.from_quat(np.c_[np.cross(v,w),1+(v*w).sum(1)])

def _direction(s,e,h):
    return np.c_[s*np.sin(e)*np.cos(h),-np.cos(e),np.sin(e)*np.sin(h)]

def apply(z,rig,side,events):
    """Write a continuous single-arm sequence, preserving opposite-side data."""
    s,k={'L':(1,33),'R':(-1,60)}[side]
    track=np.empty((len(z),5))
    cursor=0
    for event in events:
        start,end=event['start'],event['end']
        if start!=cursor or not start<end<=len(z):
            raise ValueError('arm events must cover the timeline contiguously')
        track[start:end]=_event(event)
        cursor=end
    if cursor!=len(z) or not cursor:raise ValueError('incomplete arm track')
    # Smooth polar coordinates rather than quaternions. This also keeps
    # transitions from overhead to low poses on the outside of the torso.
    x=gaussian_filter1d(track,1.35,axis=0,mode='nearest')
    for event in events[1:]:
        i=event['start']
        radius=min(13,i,len(z)-i)
        u=np.linspace(0,1,2*radius)[:,None]
        f=u*u*(3-2*u)
        x[i-radius:i+radius]=(1-f)*x[i-radius]+f*x[i+radius-1]
    e,h,b,l,w=np.radians(gaussian_filter1d(x,1.35,axis=0,mode='nearest')).T
    arm=_direction(s,e,h)
    fore=_direction(s,b,l)
    # A curl must not double the forearm back beyond the elbow's limit.
    dot=np.clip((arm*fore).sum(1),-1,1)
    limit=np.deg2rad(134)
    over=dot<np.cos(limit)
    if over.any():
        tangent=_unit(fore[over]-arm[over]*dot[over,None])
        fore[over]=arm[over]*np.cos(limit)+tangent*np.sin(limit)
    base=np.array([s*.814,-.581,0.])
    shoulder=Rotation.from_euler('z',s*.14*np.maximum(0,e-1.1)[:,None])
    upper=_align(base,arm)
    lower=_align(arm,fore)*upper
    wrist=Rotation.from_euler('z',s*w[:,None])
    for i,rot in enumerate([shoulder,shoulder.inv()*upper,upper.inv()*lower,wrist]):
        q=rot.as_quat()*[-1,-1,1,1]
        # Equivalent quaternion signs are chosen to be continuous over time.
        q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
        if i==2:
            q=_unit(gaussian_filter1d(q,2.,axis=0,mode='nearest'))
        z[:,k+4*i:k+4*i+4]=q

def _audit():
    from roll8_data import Renderer,render,g,cv2,Tilt
    import json
    folder=g.root/'artifacts/action_query/primitives/arms'
    folder.mkdir(parents=True,exist_ok=True)
    def make(ops,seed,n):
        rng=np.random.default_rng(seed)
        return [dict(op=op,start=i*n,end=(i+1)*n,strength=rng.uniform(.45,1.),
                     direction=int(rng.choice([-1,1])),cycles=1+int(n>=64),seed=seed+i)
                for i,op in enumerate(ops)]
    worst=0.;peak=0.;peakbend=0.
    for i in range(60):
        rng=np.random.default_rng(i+709)
        n=int(rng.integers(32,94))
        events=make(rng.permutation(OPS),i,n)
        for side,k in [('L',33),('R',60)]:
            z=np.zeros((n*len(OPS),87),'f')
            apply(z,None,side,events)
            assert not z[:,:k].any() and not z[:,k+16:].any()
            q=z[:,k:k+16].reshape(-1,4,4)
            assert np.allclose(np.linalg.norm(q,axis=2),1) and np.isfinite(q).all()
            speeds=np.degrees(2*np.arccos(np.clip((q[1:]*q[:-1]).sum(2),-1,1)))
            worst=max(worst,float(speeds.max()))
            peakbend=max(peakbend,float(np.degrees(2*np.arccos(np.abs(q[:,2,3]))).max()))
            peak=max(peak,float(speeds[n-1::n].max()))
    stats=dict(timelines=120,events=120*len(OPS),peak_deg_frame=worst,boundary_deg_frame=peak,elbow_deg=peakbend)
    print(stats,flush=True)
    (folder/'numeric.json').write_text(json.dumps(stats))
    class Preview(Tilt):
        uses_rig=True
        def __init__(self,j):
            self.j=j;self.body=['01','03','05','07','08','09'][j%6]
            self.bottom=384;self.target=np.zeros(240)
        def edit(self,z,rig):
            z[:]=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0]
            z[:,11]=-.068/.105
            for side,i in [('L',0),('R',1)]:
                seq=[OPS[(self.j*4+2*m+i)%len(OPS)] for m in range(2)]
                apply(z,rig,side,make(seq,701+self.j+17*i,120))
    ren=Renderer(indoor=True)
    rows=[]
    try:
        indices=[i for i in range(500,890) if abs(np.random.default_rng(8150+840+i).uniform(-np.pi,np.pi))<.70]
        for j in range(8):
            rgb,_,_=render(ren,indices[j],roll=Preview(j))
            rows.append(np.hstack([cv2.resize(rgb[t],(107,184))[:,:,::-1] for t in (12,35,75,116,132,155,201,222)]))
    finally:ren.close()
    cv2.imwrite(str(folder/'sample.jpg'),np.vstack(rows))
if __name__=='__main__':_audit()
