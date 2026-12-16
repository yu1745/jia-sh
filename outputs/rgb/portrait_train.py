"""Portrait training; evaluate unchanged weights on the landscape stress set."""
from train_rgb import *
import train_rgb as base
def frames(mode,c,idx):
    wide=mode=='wide'
    h,w=(144,256) if wide else (256,144)
    a=cv2.imread(str(W/'rgb'/(mode+str(c['seed'])+'.png')))
    assert a.shape==(10*h,10*w,3)
    seq=a.reshape(10,h,10,w,3).transpose(0,2,1,3,4).reshape(100,h,w,3)
    return seq
def lensdata(mode,testonly=False):
    jobs=json.loads((H/(mode+'.json')).read_text())
    if testonly:jobs=jobs[16:48]
    wide=mode=='wide'
    h,w=(108,192) if wide else (192,108)
    pad=(0,0,2,2) if wide else (2,2,0,0)
    out=torch.empty((len(jobs),25,h+(4 if wide else 0),w+(0 if wide else 4),12),dtype=torch.uint8,device=D)
    joints=[];angles=[];uv=[]
    for i,c in enumerate(jobs):
        k=c['id'];start=c['start']
        x=torch.from_numpy(frames(mode,c,i)[:,:,:,::-1].copy()).to(D)
        x=F.pad(F.interpolate(x.permute(0,3,1,2).float(),size=(h,w),mode='bilinear',align_corners=False),pad,value=127)
        out[i]=x.permute(0,2,3,1).reshape(25,4,*out.shape[2:4],3).permute(0,2,3,1,4).reshape_as(out[i]).round().byte()
        M=camera(c)
        j=np.fromfile(W/f'motion/{k}.bin','f').reshape(-1,17,3)[start:start+100:4]@M.T+[0,-c['height'],c['distance']]
        pitch=np.arctan2(c['aim']-c['height'],c['distance'])
        co,si=np.cos(pitch),np.sin(pitch)
        proj=j@np.array([[1,0,0],[0,co,si],[0,-si,co]])
        u=.5+proj[:,:,:2]*[h/w,-1]/(proj[:,:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
        u=(u*[w,h]+[pad[0],pad[2]])/[out.shape[3],out.shape[2]]
        q=np.load(H.parent/f'labels/{k}.npz')['rotation_xyzw'][start:start+100:4]
        angles.append(M@Rotation.from_quat(q).as_matrix());joints.append(j);uv.append(u)
    j,r,u=[torch.tensor(np.stack(a),device=D,dtype=torch.float32) for a in (joints,angles,uv)]
    p=j[:,:,11:13].mean(2)
    print(mode,'static, outside',float(p[:,:,2].sub(p[:,:1,2]).abs().mean()*1000),float(((u<0)|(u>1)).any(-1).float().mean()),flush=True)
    return out,u,p-p[:,:1],r
def grid(h,w):return torch.cartesian_prod((torch.arange(h)+.5)/h,(torch.arange(w)+.5)/w).flip(1)
class Portrait(RGB):
    def __init__(self):
        super().__init__()
        self.grid=grid(24,14)
if __name__=='__main__':
    torch.set_num_threads(3);cv2.setNumThreads(1)
    print(torch.cuda.get_device_name(),flush=True)
    base.RGB=Portrait
    with torch.cuda.stream(torch.cuda.Stream()):
        data=lensdata('portrait')
        for seed in [551,907,177]:
            train(data,'portrait'+str(seed),seed,1600)
        del data
        torch.cuda.empty_cache()
        x,u,p,r=lensdata('wide')
        for seed in [551,907,177]:
            m=Portrait().cuda()
            m.load_state_dict(torch.load(H/f'portrait{seed}.pt',weights_only=True)['state'])
            m.grid=grid(14,24).cuda()
            z,a=infer(m,x)
            np.savez(H/f'wide{seed}.npz',pred=z.cpu().numpy(),gt=p.cpu().numpy(),rot=matrix(a).cpu().numpy(),ref=r.cpu().numpy())

