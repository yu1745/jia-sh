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
pilot=Fusion()
pilot.load_state_dict(torch.load(HERE/'pilot.pt',map_location='cpu',weights_only=True)['model'])
pilot.eval()
scale=torch.load(HERE/'pilot.pt',map_location='cpu',weights_only=True)['scale']
stats=[]
for key in [12,1,3,420,3330,6780]:
    id=key if key<20 else 12
    source='rocket_rgb' if key<20 else 'extra_rgb'
    path=work/(f'rocket_{id}_cache.npz' if key<20 else f'new_{key}_cache.npz')
    f=np.load(path)['frames']
    c=np.load(path)
    kp=c['xy'][:,:34].reshape(-1,17,2)
    u=c['xy']
    local=(kp-u[:,None,34:36])/u[:,None,36:]
    pose=np.c_[local.reshape(len(f),34),u[:,34:],np.diff(u,axis=0,prepend=u[:1])*30]
    v=torch.tensor(c['features'],dtype=torch.float32)
    with torch.inference_mode():
        prev=pilot(torch.tensor(pose,dtype=torch.float32)[None],v[None])[0]
    oldpos=(prev[:,:3]*scale).numpy().cumsum(0)
    oldpos-=oldpos[0].copy()
    oldrot=matrix(prev[:,3:])
    x,y,z,w=np.load(out/f'labels/{id}.npz')['rotation_xyzw'][f].T
    y=torch.tensor(np.c_[oldpos,1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],dtype=torch.float32)
    cache=np.load(path)
    xy=(torch.tensor(cache['xy'][:,:34],dtype=torch.float32).reshape(1,-1,17,2)-.5)*torch.tensor([1.,-1.])*(2*np.tan(np.deg2rad(17)).item())
    feat,h,base=inputs(xy)
    with torch.inference_mode():
        bare=model(feat,None)
        bare[:,:,:1]=calibrated_depth(xy,base+bare[:,:,:1])-base
        loc,R0=decode(bare,h,base)
        xyz=(loc[0]-loc[0,0]).numpy()
        pred=model(feat,v[None])
        pred[:,:,:1]=calibrated_depth(xy,base+pred[:,:,:1])-base
        coords,rot=decode(pred,h,base)
    est=(coords[0]-coords[0,0]).numpy()
    raw=np.load(out/f'labels/{id}.npz')['position'][f]
    raw=raw-raw[0]
    A=matrix(y[:,3:]);B=rot[0].numpy()
    assert np.allclose(np.linalg.det(B),1,atol=1e-4)
    a=series(raw,A);b=series(est,B)
    b[:,3:]-=360*np.round((b[0,3:]-a[0,3:])/360)
    err=np.degrees(np.arccos(np.clip(((A*B).sum((1,2))-1)/2,-1,1)))
    dist=np.linalg.norm(raw-est,axis=1)
    older=series(oldpos,oldrot)
    older[:,3:]-=360*np.round((older[0,3:]-a[0,3:])/360)
    olderr=np.degrees(np.arccos(np.clip(((A*oldrot).sum((1,2))-1)/2,-1,1)))
    olddist=np.linalg.norm(raw-oldpos,axis=1)
    row=[id,f[0],olddist.mean(),dist.mean(),olderr.mean(),err.mean(),olddist[-1],dist[-1]]
    print(np.round(row,3), 'MAE',abs(a-b).mean(0).round(2))
    stats.append(row)
    names='x,y,z,roll_deg,pitch_deg,yaw_deg'.split(',')
    head='frame,time_s,'+','.join(s+k for s in ['vmd_','pred_'] for k in names)+',position_error_mmd,angle_error_deg'
    np.savetxt(HERE/f'fixed_{key}.csv',np.c_[f,np.arange(len(f))/30,a,b,dist,err],header=head,fmt=['%d']+['%.7f']*15,delimiter=',',comments='')
    poseonly=series(xyz,R0[0].numpy())
    poseonly[:,3:]-=360*np.round((poseonly[0,3:]-a[0,3:])/360)
    err0=np.degrees(np.arccos(np.clip(((A*R0[0].numpy()).sum((1,2))-1)/2,-1,1)))
    clips[key]=dict(pose=poseonly.round(6).tolist(),poseerr=err0.tolist(),posedist=np.linalg.norm(xyz-raw,axis=1).tolist(),old=older.round(6).tolist(),olderr=olderr.tolist(),olddist=olddist.tolist(),frame=int(f[0]),a=a.round(6).tolist(),b=b.round(6).tolist(),err=err.tolist(),dist=dist.tolist(),images=[base64.b64encode((work/f'{source}/{id}_{j}.jpg').read_bytes()).decode() for j in f])
(work/'fixed.json').write_text(json.dumps(clips))

np.savetxt(HERE/'comparison.csv',stats,delimiter=',',fmt=['%d','%d']+['%.5f']*6,header='vmd,start_frame,old_position,new_position,old_angle,new_angle,old_end,new_end',comments='')
