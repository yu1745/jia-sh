from train import Fusion,clip,HERE
import numpy as np,torch,json,base64
from torch.nn.functional import normalize
out=HERE.parent
work=out.parent/'work'
from anchor import Net,inputs,decode,calibrated_depth
ck=torch.load(HERE/'anchor.pt',map_location='cpu',weights_only=True)
model=Net()
model.load_state_dict(ck['model'])
model.eval()
torch.set_num_threads(3)
def matrix(a):
    x=normalize(a[:,0:3])
    z=normalize(torch.linalg.cross(x,a[:,3:6]))
    return torch.stack([x,torch.linalg.cross(z,x),z],2).numpy()
def series(p,R):
    pitch=np.arcsin(np.clip(-R[:,1,2],-1,1))
    yaw=np.arctan2(R[:,0,2],R[:,2,2])
    roll=np.arctan2(R[:,1,0],R[:,1,1])
    ang=np.degrees(np.unwrap(np.c_[roll,-pitch,-yaw],axis=0))
    return np.c_[-p[:,2],p[:,0],p[:,1],ang]
clips={}

rows=[]
rng=np.random.default_rng(42)
for key in [12,420,3330,6780]:
    c=np.load(work/('rocket_12_cache.npz' if key==12 else f'new_{key}_cache.npz'))
    f=c['frames']
    labels=np.load(out/'labels/12.npz')
    gt=labels['position'][f];gt=gt-gt[0]
    x,y,z,w=labels['rotation_xyzw'][f].T
    A=matrix(torch.tensor(np.c_[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)]))
    v=torch.tensor(c['features'],dtype=torch.float32)
    u=c['xy']
    kp=u[:,:34].reshape(-1,17,2)
    for mode,sigma in [('clean',0),('hip',.5),('hip',1),('hip',2),('all',1)]:
        n=1 if sigma==0 else 12
        offsets=rng.normal(size=(n,len(f),17,2))*sigma*u[None,:,36:37,None]/224
        if mode=='hip':
            offsets[:,:,:11]=0;offsets[:,:,13:]=0
        xy=(torch.tensor(kp[None]+offsets,dtype=torch.float32)-.5)*torch.tensor([1.,-1.])*(2*np.tan(np.deg2rad(17)).item())
        feat,h,base=inputs(xy)
        for enabled in (True,False):
            with torch.inference_mode():
                pred=model(feat,v[None] if enabled else None)
                pred[:,:,:1]=calibrated_depth(xy,base+pred[:,:,:1])-base
                coords,rot=decode(pred,h,base)
            est=(coords-coords[:,:1]).numpy()
            err=np.degrees(np.arccos(np.clip(((A[None]*rot.numpy()).sum((-2,-1))-1)/2,-1,1)))
            dist=np.linalg.norm(gt[None]-est,axis=2)
            rows.append([f[0],mode,sigma,int(enabled),dist.mean(),err.mean()])
import csv
with (HERE/'sensitivity.csv').open('w',newline='') as h:
    writer=csv.writer(h);writer.writerow(['start','joints','sigma_px','DINO','pos_MMD','angle_deg']);writer.writerows(rows)
for k in range(10):
    print(rows[k][1:4],np.mean([r[-2:] for r in rows[k::10]],0))
