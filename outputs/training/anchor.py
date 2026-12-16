"""Fixed-camera, calibrated scale experiment. Only 1 and 3 supply training examples."""
from pathlib import Path
import numpy as np, torch, time
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'work'
D='cuda' if torch.cuda.is_available() else 'cpu'
def tensor(x):return torch.as_tensor(x,device=D,dtype=torch.float32)
def load(k):
    xyz=np.fromfile(W/f'joints_{k}.bin',np.float32).reshape(-1,18,3)
    a=np.load(HERE.parent/f'labels/{k}.npz')
    x,y,z,w=a['rotation_xyzw'].T
    # In renderer coordinates: (-x,-y,z,w)
    x,y=-x,-y
    R=np.c_[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)]
    c=np.load(W/f'rocket_{k}_cache.npz')
    return tensor(xyz[:,:17]),tensor(R.reshape(-1,2,3)),tensor(c['features']),torch.as_tensor(c['frames'],device=D)
def length(a):return torch.linalg.vector_norm(a,dim=-1,keepdim=True).clamp_min(.0001)
def projection(j):
    return (j[...,:2]-j.new_tensor([0,1.05]))/(9-j[...,2:])
def inputs(xy):
    h=xy[:,:,11:13].mean(2)
    s=length(xy[:,:,4]-h).clamp_min(.021)
    p=(xy-h[:,:,None])/s[:,:,None]
    pairs=[(11,12),(5,6),(3,4),(0,3),(1,2),(4,11),(4,12),(5,3),(6,3),(1,0),(2,0),(13,11),(14,12),(15,13),(16,14)]
    delta=torch.stack([p[:,:,i]-p[:,:,j] for i,j in pairs],2)
    lens=length(delta)
    base=.365/s
    f=torch.cat([p.flatten(2),delta.flatten(2),lens.squeeze(-1),h*6,(base-9)*.5],-1)
    # Ratios of local projected lengths encode tilt and perspective.
    a=xy[:,:,[4,3,11,11,12,1,0,0]]
    b=xy[:,:,[3,0,12,13,14,2,1,2]]
    ray=(a+b)/2
    chord=((a-b).square().sum(-1)-((a-b)*ray).sum(-1).square()/(1+ray.square().sum(-1))).clamp_min(1e-10).sqrt()
    ref=xy.new_tensor([.1736634,.0703006,.176737,.42606,.42606,.062,.1364,.1364])
    ratio=chord*base/ref-1
    bias=(xy[:,:,4]-h)/s
    features=torch.cat([f,torch.asinh(35*ratio),bias*4,((xy[:,:,3]-xy[:,:,4])/s)*10],dim=-1)
    return features,h,base
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(94,160)
        self.rgb=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,64),nn.GELU(),nn.Linear(64,160))
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(160,160,3,padding=d,dilation=d,padding_mode='replicate'),nn.GELU(),nn.Conv1d(160,160,1)) for d in (1,2,4,8))
        self.end=nn.Sequential(nn.Linear(160,128),nn.GELU(),nn.Linear(128,7))
    def forward(self,f,v=None):
        x=self.inp(f)
        if v is not None:x=x+.12*self.rgb(v.mean(-2))
        x=x.transpose(1,2)
        for block in self.blocks:x=x+block(x)
        return self.end(x.transpose(1,2))
def decode(y,h,base):
    depth=base+y[:,:,:1]
    pos=torch.cat([h*depth,9-depth],-1)*y.new_tensor([1,1,-1])/.105
    a=F.normalize(y[:,:,1:4],dim=-1)
    c=F.normalize(torch.linalg.cross(a,y[:,:,4:]),dim=-1)
    b=torch.linalg.cross(c,a)
    R=torch.stack([a,b,c],-1)
    flip=y.new_tensor([1,1,-1])
    return pos,R*flip[:,None]*flip[None,:]
def train(steps=1900):
    torch.manual_seed(19)
    torch.set_float32_matmul_precision('high')
    ds=[load(k) for k in (1,3)]
    m=Net().to(D)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=D=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00004)
    B,T=32,49
    start=time.perf_counter()
    for step in range(steps):
        j,r,v,ix=ds[step%2]
        t=torch.randint(len(j)-T+1,(B,1),device=D)+torch.arange(T,device=D)
        sub=torch.randint(len(ix)-T+1,(4,1),device=D)+torch.arange(T,device=D)
        t[:4]=ix[sub]
        pts=j[t]
        origin=pts[:,0,11:13].mean(1)[:,None,None]
        theta=(torch.rand(B,device=D)-.5)*6.283185
        theta[:4]=0
        c,s=theta.cos(),theta.sin()
        z=torch.zeros_like(c)
        rot=torch.stack([c,z,s,z,z+1,z,-s,z,c],-1).reshape(B,1,3,3)
        delta=(torch.rand(B,1,1,3,device=D)-.5)*tensor([2.6,.38,3.8])
        delta[:4]=0
        tilt=(torch.rand(B,device=D)-.5)*.54
        tilt[:4]=0
        ct,st=tilt.cos(),tilt.sin()
        pitch=torch.stack([z+1,z,z,z,ct,-st,z,st,ct],-1).reshape(B,1,3,3)
        center=pts[:,:,11:13].mean(2,keepdim=True)
        pts=(pts-center)@pitch.transpose(-1,-2)+center
        pts=(pts-origin)@rot.transpose(-1,-2)+origin+delta
        rot=rot@pitch
        target=(r[t]@rot.transpose(-1,-2)).flatten(2)
        f,h,base=inputs(projection(pts))
        depth=9-pts[:,:,11:13,2].mean(2,keepdim=True)
        a=m.inp(f)
        rgb=m.rgb(v[sub].mean(-2))
        a=torch.cat([a[:4]+.12*rgb,a[4:]],0).transpose(1,2)
        for block in m.blocks:a=a+block(a)
        y=m.end(a.transpose(1,2))
        diff=y[:,:,1:]-target
        e=y[:,:,:1]+base-depth
        wt=tensor([1.,2.,1.,2.,1.,2.])
        loss=(diff.abs()*wt).mean()+.5*e.abs().mean()+.25*e.diff(dim=1).abs().mean()+.3*diff.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if step in (0,99,499,999,steps-1):
            print(step+1,loss.item(),time.perf_counter()-start,flush=True)
    torch.save(dict(model=m.state_dict(),steps=steps),HERE/'anchor.pt')
if __name__=='__main__':train()

def calibrated_depth(xy,netdepth):
    # Fixed Rocketbox 01 scale measured at rest. Each length provides a depth
    # estimate biased high when its segment points into the camera.
    h=xy[:,:,11:13].mean(2)
    a=xy[:,:,[4,3,11,11,12]]
    b=xy[:,:,[3,0,12,13,14]]
    ray=(a+b)/2
    delta=a-b
    chord=(delta.square().sum(-1)-(ray*delta).sum(-1).square()/(1+ray.square().sum(-1))).clamp_min(1e-10).sqrt()
    estimates=xy.new_tensor([.1736634,.0703006,.176737,.42606,.42606])/chord
    torso=.366/length(xy[:,:,4]-h)
    best=torch.cat((estimates,torso),-1).topk(2,largest=False).values
    floor=best[:,:,:1]
    near=floor+.5*(best[:,:,1:]-floor).clamp(max=.105)
    depth=near+.15*(netdepth-near).clamp(-.105,.105)
    # Symmetric offline smoothing, leave steady velocity unchanged in the interior.
    z=F.pad(depth.transpose(1,2),(3,3),mode='replicate')
    return F.conv1d(z,xy.new_tensor([1,2,3,4,3,2,1]).view(1,1,-1)/16).transpose(1,2)
