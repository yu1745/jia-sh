from train import Fusion,clip,HERE
import numpy as np,torch,json,base64
from torch.nn.functional import normalize
out=HERE.parent
work=out.parent/'work'
ck=torch.load(HERE/'pilot.pt',map_location='cpu',weights_only=True)
model=Fusion()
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
for id in [12,1,3]:
    f=np.load(work/f'rocket_{id}_cache.npz')['frames']
    p,v,y=[torch.tensor(x,dtype=torch.float32) for x in clip(id)]
    with torch.inference_mode(): pred=model(p[None],v[None])[0]
    vel=pred[:,:3].numpy()*ck['scale'].numpy()
    est=vel.cumsum(0)-vel[0]
    raw=np.load(out/f'labels/{id}.npz')['position'][f]
    raw=raw-raw[0]
    A=matrix(y[:,3:]);B=matrix(pred[:,3:])
    assert np.allclose(np.linalg.det(B),1,atol=1e-4)
    a=series(raw,A);b=series(est,B)
    b[:,3:]-=360*np.round((b[0,3:]-a[0,3:])/360)
    err=np.degrees(np.arccos(np.clip(((A*B).sum((1,2))-1)/2,-1,1)))
    dist=np.linalg.norm(raw-est,axis=1)
    print(id,f[0],np.round(a.min(0),2),np.round(a.max(0),2),np.round(b.min(0),2),np.round(b.max(0),2),err.mean(),dist.mean(),dist[-1])
    names='x,y,z,roll_deg,pitch_deg,yaw_deg'.split(',')
    head='frame,time_s,'+','.join(s+k for s in ['vmd_','pred_'] for k in names)+',position_error_mmd,angle_error_deg'
    np.savetxt(HERE/f'overlay_{id}.csv',np.c_[f,np.arange(len(f))/30,a,b,dist,err],header=head,fmt=['%d']+['%.7f']*15,delimiter=',',comments='')
    clips[id]=dict(frame=int(f[0]),a=a.round(6).tolist(),b=b.round(6).tolist(),err=err.tolist(),dist=dist.tolist(),images=[base64.b64encode((work/f'rocket_rgb/{id}_{j}.jpg').read_bytes()).decode() for j in f])
(work/'overlay.json').write_text(json.dumps(clips))
