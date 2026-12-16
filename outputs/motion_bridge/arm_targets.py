"""Visible per-arm motion distillation. No names, body orientation or final axes required."""
from motion import *
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,minimum_filter1d,percentile_filter
def make(x,valid):
    # x is [N,T,6,2] in screen coords, y up, COCO shoulder/elbow/wrist pairs.
    z=gaussian_filter1d(x,1.05,axis=1,mode='nearest')
    a,e,w=z[:,:,:2],z[:,:,2:4],z[:,:,4:6]
    length=np.linalg.norm(e-a,axis=-1)+np.linalg.norm(w-e,axis=-1)
    # Share a scale between left and right. Use only visible upper arms.
    scale=percentile_filter(length,80,size=(1,31,2),mode='nearest').clip(.01)
    r=((.78*w+.22*e-a)/scale[...,None]).clip(-1.3,1.3)
    dx=r-gaussian_filter1d(r,11.4,axis=1,mode='nearest')
    span=maximum_filter1d(r,29,axis=1)-minimum_filter1d(r,29,axis=1)
    def step(v,lo,hi):
        u=((v-lo)/(hi-lo)).clip(0,1)
        return u*u*(3-2*u)
    gate=step(abs(dx),.10,.58)*step(span,.38,1.02)
    swing=np.sign(dx)*gate
    agg=swing.sum(2)/np.maximum(1.,np.abs(swing).sum(2))
    t=np.concatenate([r.reshape(len(z),240,4),dx.reshape(len(z),240,4),swing.reshape(len(z),240,4),agg],-1)
    t=gaussian_filter1d(t,1.35,axis=1,mode='nearest')
    ok=np.repeat(valid,2,axis=-1)
    weights=np.concatenate([ok,ok,ok,ok[:,:,:2]&ok[:,:,2:]],-1)
    return t.astype('f'),weights
def prepare():
    j=semantic_motion()[:,:,:6].cpu().numpy()
    # Weak perspective, matching the screen axes. Constant root offsets cancel out.
    y,w=make(j[:,:,:,:2],np.ones((len(j),240,2),bool))
    y=np.concatenate([y,y[-65:],y[-65:]])
    a=np.load(P/'emokine.npz')
    kp=a['kp'][:,:,:6]
    ok=(kp[:,:,:,2].reshape(-1,240,3,2).min(2)>.60)&a['visible'][:,:,None]
    ok=minimum_filter1d(ok.astype('i'),5,axis=1).astype(bool)
    real,wt=make(kp[:,:,:,:2]*np.float32([1,-1]),ok)
    # Separate sensor reference for diagnostics, never the paired training target.
    gt,mask=make(a['j'][:,:,:6,:2],np.repeat(a['valid'][:,:,None],2,axis=2))
    print(y.shape,real.shape,'coverage',wt[:42].mean(),'positive',np.mean(abs(y[:1764,:,-2:])>=.35,axis=(0,1)))
    np.savez(P/'arm_targets.npz',y=y,real=real,w=wt,gt=gt,mask=mask)
if __name__=='__main__':prepare()
