"""CUDA-only RGB -> camera-space displacement and rotation. No pretrained vision models."""
import json,sys,cv2,numpy as np,time,torch,csv,math
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
D='cuda'
def camera(c):
    a=c['theta'];co,si=np.cos(a),np.sin(a)
    return np.array([[co,0,si],[0,1,0],[-si,0,co]])
def load(far=False,paired=False):
    jobs=json.loads(((H.parent/'vision_scale/manifest.json') if far else H/'close.json').read_text())
    if paired:jobs=jobs+[c for c in jobs if 'shift' in c]
    out=torch.empty((len(jobs),25,128,128,12),dtype=torch.uint8,device=D)
    joints=[];angles=[];uv=[]
    for i,c in enumerate(jobs):
        k=c['id'];start=c['start']
        im=cv2.imread(str(W/'rgb'/(('shift' if i>=336 else 'near'*(not far))+str(c['seed'])+'.png')))
        assert im.shape==(1600,1600,3)
        seq=im.reshape(10,160,10,160,3).transpose(0,2,1,3,4).reshape(100,160,160,3)
        x=torch.from_numpy(seq[:,:,:,::-1].copy()).to(D)
        x=F.interpolate(x.permute(0,3,1,2).float(),size=128,mode='bilinear',align_corners=False)
        out[i]=x.permute(0,2,3,1).reshape(25,4,128,128,3).permute(0,2,3,1,4).reshape(25,128,128,12).round().byte()
        M=camera(c)
        j=np.fromfile(W/f'motion/{k}.bin','f').reshape(-1,17,3)[start:start+100:4]@M.T+[0,-c['height'],c['distance']]
        if i>=336:j[:,:,2]+=np.array(c['shift'])[::4,None]
        u=.5+j[:,:,:2]*[1,-1]/(j[:,:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
        q=np.load(H.parent/f'labels/{k}.npz')['rotation_xyzw'][start:start+100:4]
        angles.append(M@Rotation.from_quat(q).as_matrix());joints.append(j);uv.append(u)
    j,r,u=[torch.tensor(np.stack(a),device=D,dtype=torch.float32) for a in (joints,angles,uv)]
    p=j[:,:,11:13].mean(2)
    return out,u,p-p[:,:1],r
def block(a,b,k,s,p):
    return nn.Sequential(nn.Conv2d(a,b,k,s,p,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class RGB(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(block(12,48,6,4,1),block(48,64,3,2,1),block(64,64,3,1,1),block(64,64,3,1,1))
        self.heat=nn.Conv2d(64,17,1)
        self.visual=nn.Sequential(block(64,80,3,2,1),block(80,96,3,2,1),nn.AdaptiveAvgPool2d(1))
        self.proj=nn.Sequential(nn.Linear(96+68,128),nn.LayerNorm(128),nn.SiLU())
        self.layers=nn.ModuleList(nn.Sequential(nn.Conv1d(128,128,3,padding=d,dilation=d,padding_mode='replicate'),nn.GroupNorm(8,128),nn.SiLU(),nn.Dropout(.12),nn.Conv1d(128,128,1)) for d in (1,2,4))
        self.final=nn.Linear(128,9)
        z=(torch.arange(16)+.5)/16
        self.register_buffer('grid',torch.cartesian_prod(z,z).flip(1))
    def forward(self,x):
        b=len(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.stem(x.flatten(0,1).permute(0,3,1,2))
            logits=self.heat(a).flatten(2).float()
            v=self.visual(a).reshape(b,25,96).float()
        u=(logits.softmax(-1)@self.grid).reshape(b,25,34)
        a=self.proj(torch.cat([(u-.5)*4,(u-u.mean(1,keepdim=True))*10,v],-1)).transpose(1,2)
        for layer in self.layers:a=a+layer(a)
        y=self.final(a.transpose(1,2))
        return (y[:,:,:3]-y[:,:1,:3])*.18,y[:,:,3:],logits
def matrix(u):
    a=F.normalize(u[...,:3],dim=-1)
    c=F.normalize(torch.linalg.cross(a,u[...,3:]),dim=-1)
    return torch.stack([a,torch.linalg.cross(c,a),c],-1)
def angle(u,r):return ((((matrix(u)*r).sum((-2,-1))-1)*.5).clamp(-1,1).acos().rad2deg())
@torch.no_grad()
def infer(m,x):
    m.eval()
    out=[m(a.float()/127.5-1)[:2] for a in x.split(8)]
    m.train()
    return tuple(map(torch.cat,zip(*out)))
def train(data,name,seed,steps):
    torch.manual_seed(seed)
    x,u,p,r=data
    m=RGB().cuda()
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True,capturable=True)
    def step():
        if len(x)>336:
            ix=torch.randint(48,192,(3,),device=D)
            idx=torch.cat([ix,ix+288,torch.randint(48,336,(2,),device=D)])
        else:idx=torch.randint(48,len(x),(8,),device=D)
        a=x[idx].float()/127.5-1.
        a=a*(.8+.4*torch.rand(8,1,1,1,1,device=D))+.2*torch.rand(8,1,1,1,1,device=D)-.1
        pred,rot,hm=m(a)
        gt=u[idx].reshape(-1,17,1,2)
        weights=(-((gt-m.grid)*16).square().sum(-1)/.85).softmax(-1)
        lossmap=-(weights*hm.log_softmax(-1)).sum(-1).mean()
        dp=pred-p[idx]
        target=r[idx][...,:2].transpose(-1,-2).flatten(-2)
        loss=dp.abs().mean()*3+dp[:,:,2].abs().mean()*3+dp.diff(dim=1).abs().mean()*2+.32*(rot-target).abs().mean()+.17*lossmap
        if len(x)>336:loss=loss+1.5*(dp[:3,:,2]-dp[3:6,:,2]).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    torch.cuda.synchronize();start=time.perf_counter();best=1e6;log=[]
    for i in range(13,steps+1):
        g.replay()
        if i%200==0 or i==50:
            z,a=infer(m,x[:16])
            e=(z-p[:16]).abs().mean((0,1))*1000
            row=[i,loss.item(),*e.tolist(),angle(a,r[:16]).mean().item(),time.perf_counter()-start,torch.cuda.max_memory_allocated()/1e6]
            print(name,np.round(row,3),flush=True);log.append(row)
            if row[4]<best:
                best=row[4];torch.save(dict(state=m.state_dict(),step=i,seed=seed),H/(name+'.pt'))
    with open(H/(name+'_loss.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow('step loss val_x_mm val_y_mm val_depth_mm val_rot_deg seconds peak_MB'.split());w.writerows(log)
    ck=torch.load(H/(name+'.pt'),weights_only=True);m.load_state_dict(ck['state'])
    pred,rot=infer(m,x[16:48])
    print('TEST',name,ck['step'],(pred-p[16:48]).abs().mean((0,1))*1000,angle(rot,r[16:48]).mean(),flush=True)
    np.savez(H/(name+'.npz'),pred=pred.cpu().numpy(),gt=p[16:48].cpu().numpy(),rot=matrix(rot).cpu().numpy(),ref=r[16:48].cpu().numpy())
if __name__=='__main__':
    torch.set_num_threads(3);cv2.setNumThreads(1)
    print(torch.cuda.get_device_name(),flush=True)
    far=sys.argv[1]=='far'
    with torch.cuda.stream(torch.cuda.Stream()):
        data=load(far,sys.argv[1]=='paired')
        for seed in map(int,sys.argv[2:]):
            train(data,sys.argv[1]+str(seed),seed,1600)

