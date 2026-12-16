"""RTMPose COCO -> Rocketbox landmarks. Fit on 1,3 only."""
from rtm_data import *
import torch
from anchor import Net,inputs,decode,calibrated_depth
torch.set_num_threads(3)
def smooth(a,sigma=1.6):
    r=int(np.ceil(sigma*3))
    w=np.exp(-.5*(np.arange(-r,r+1)/sigma)**2)
    return np.tensordot(np.lib.stride_tricks.sliding_window_view(np.pad(a,[(r,r)]+[(0,0)]*(a.ndim-1),mode='edge'),2*r+1,axis=0),w/w.sum(),axes=1)
def features(p,upper=False):
    ref=p[:,5:7].mean(1,keepdims=True)
    sel=list(range(7)) if upper else list(range(7))+[11,12]
    return (p[:,sel]-ref).reshape(len(p),-1),ref
def fit(clips):
    u,z=[np.concatenate([clips[k][j] for k in (1,3)]) for j in (0,1)]
    target=crop(u)
    weights=[]
    for upper in (False,True):
        f,ref=features(z[:,:,:2],upper)
        x=np.c_[f,np.ones(len(f))*20]
        y=(target-ref).reshape(len(x),-1)
        weights.append(np.linalg.solve(x.T@x+np.eye(x.shape[1])*700,x.T@y))
    return weights
def adapt(z,box,weights,mode):
    coords=z[:,:,:2]
    base=coords.copy()
    for upper,w in enumerate(weights):
        f,ref=features(coords,upper)
        out=(np.c_[f,np.ones(len(f))*20]@w).reshape(-1,17,2)+ref
        if not upper:base[:,:5]=out[:,:5];aligned=out
    act=np.zeros(len(z))
    if mode!='direct':
        base[:,[5,6,11,12]]=aligned[:,[5,6,11,12]]
        if mode=='gate':
            hip=z[:,11:13,2].mean(1)
            sh=z[:,5:7,2].mean(1)
            act=smooth(np.clip((.79-hip)/.22,0,1)*np.clip((sh-.55)/.3,0,1)*.65)
            off=(out[:,11:13]-base[:,11:13]).mean(1)
            base[:,11:13]+=act[:,None,None]*np.clip(off,-8,8)[:,None]
    uv=(base-112)/224*box[:,None,2:]+box[:,None,:2]
    if mode!='direct':uv=smooth(uv,1.3)
    return uv,act
def predict(net,uv,v=None,robust=True):
    xy=torch.tensor((uv-.5)*[1.,-1.]*(2*np.tan(np.deg2rad(17))),dtype=torch.float32)[None]
    feat,h,base=inputs(xy)
    with torch.inference_mode():
        pred=net(feat,None if v is None else torch.tensor(v,dtype=torch.float32)[None])
        depth=calibrated_depth(xy,base+pred[:,:,:1])
        if robust:
            # Robust depth from long torso segments, suppress high frequency jitter.
            d=depth.numpy()[0,:,0]
            filt=smooth(d,8)
            depth=torch.tensor(filt,dtype=torch.float32)[None,:,None]
        pred[:,:,:1]=depth-base
        xyz,r=decode(pred,h,base)
    return (xyz[0]-xyz[0,0]).numpy(),r[0].numpy()
def six(p,R):
    pitch=np.arcsin(np.clip(-R[:,1,2],-1,1))
    yaw=np.arctan2(R[:,0,2],R[:,2,2])
    roll=np.arctan2(R[:,1,0],R[:,1,1])
    ang=np.degrees(np.unwrap(np.c_[roll,-pitch,-yaw],axis=0))
    return np.c_[-p[:,2],p[:,0],p[:,1],ang]
def load_net():
    net=Net()
    net.load_state_dict(torch.load(H/'anchor.pt',map_location='cpu',weights_only=True)['model'])
    return net.eval()
def score(k,f,xyz,R):
    data=np.load(H.parent/f'labels/{min(k,12)}.npz')
    p=data['position'][f]
    p=p-p[0]
    x,y,z,w=data['rotation_xyzw'][f].T
    A=np.c_[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)].reshape(-1,3,3)
    a=six(p,A);b=six(xyz,R)
    b[:,3:]-=360*np.round((b[0,3:]-a[0,3:])/360)
    err=np.degrees(np.arccos(np.clip(((A*R).sum((1,2))-1)/2,-1,1)))
    dist=np.linalg.norm(xyz-p,axis=1)
    return a,b,dist,err
def run():
    net=load_net();clips=fetch();weights=fit(clips)
    np.savez(H/'align.npz',full=weights[0],upper=weights[1])
    report=[];records=json.loads((W/'fixed.json').read_text())
    for k,(u,z,v,f) in clips.items():
        record=records[str(k)];record['det']=z.round(4).tolist();record['gt']=crop(u).round(3).tolist()
        for mode in ['ideal','direct','aligned','gate','rgb']:
            uv,act=adapt(z,u[:,34:],weights,'gate' if mode=='rgb' else mode)
            if mode=='ideal':uv=u[:,:34].reshape(-1,17,2)
            xyz,R=predict(net,uv,v if mode=='rgb' else None,mode not in ('ideal','direct'))
            a,b,dist,err=score(k,f,xyz,R)
            record[mode]=dict(b=b.tolist(),err=err.tolist(),dist=dist.tolist(),act=act.tolist())
            hiperr=np.linalg.norm((uv-u[:,:34].reshape(-1,17,2))[:,11:13].mean(1),axis=1)*224/u[:,36]
            report.append([min(k,12),int(f[0]),mode,hiperr.mean(),dist.mean(),err.mean(),dist[-1],*abs(a[:,:3]-b[:,:3]).mean(0)])
            if mode=='gate':
                np.savetxt(H/f'rtm_{k}.csv',np.c_[f,a,b,dist,err,act],delimiter=',',header='frame,x,y,z,roll,pitch,yaw,pred_x,pred_y,pred_z,pred_roll,pred_pitch,pred_yaw,dist,angle,gate',comments='',fmt='%.6f')
        print(k,np.round(np.array([r[3:6] for r in report[-5:]]),2))
    with (H/'rtm_report.csv').open('w',newline='') as h:
        writer=csv.writer(h);writer.writerow(['clip','start','mode','hip_mid_px','position_mmd','angle_deg','end_mmd','X_mae','Y_mae','Z_mae']);writer.writerows(report)
    for mode in ['ideal','direct','aligned','gate','rgb']:
        print(mode,np.round(np.mean([r[3:] for r in report if r[0]==12 and r[2]==mode],0),3))
    (W/'rtmplay.json').write_text(json.dumps(records))
if __name__=='__main__':run()
