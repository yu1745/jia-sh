"""Offline COCO points + SimCC scores -> position and rotation. No label input at inference."""
from pathlib import Path
import numpy as np,torch,math,csv
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'work'
FOV=2*math.tan(math.radians(17))
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def ray(points,box):
    return ((points-112)/224*box[:,None,2:]+box[:,None,:2]-.5)*[FOV,-FOV]
def sample(k,aug=False):
    c=np.load(W/(('angle' if aug else 'train')+f'_rtm_{k}.npz'))
    f=c['frames'];u=c['xy'];z=c['z']
    assert np.all(np.diff(f)==4)
    label=np.load(HERE.parent/f'labels/{k}.npz')
    x,y,zq,w=label['rotation_xyzw'][f].T
    r=np.c_[1-2*(y*y+zq*zq),2*(x*y+zq*w),2*(x*zq-y*w),2*(x*y-zq*w),1-2*(x*x+zq*zq),2*(y*zq+x*w)]
    if aug:
        theta=np.deg2rad(((f//200)*137.508+(73 if k==1 else 213))%360)
        cs=np.cos(theta)[:,None];sn=np.sin(theta)[:,None]
        # Three.js +Y rotation expressed back in VMD coordinates.
        m=r.reshape(-1,2,3).copy()
        a=m[:,:,0].copy();b=m[:,:,2].copy()
        m[:,:,0]=cs*a-sn*b;m[:,:,2]=sn*a+cs*b
        r=m.reshape(-1,6)
    gt=(u[:,:34].reshape(-1,17,2)-.5)*[FOV,-FOV]
    depth=9-np.fromfile(W/f'joints_{k}.bin',np.float32).reshape(-1,18,3)[f,-1,2:]
    return tuple(torch.as_tensor(a,dtype=torch.float32,device=DEVICE) for a in (ray(z[:,:,:2],u[:,34:]),z[:,:,2],gt,r,depth))
def norm(x):return x.square().sum(-1,keepdim=True).clamp_min(1e-10).sqrt()
from functools import lru_cache
@lru_cache(maxsize=8)
def pair_index(device,indices):
    return torch.tensor(indices,dtype=torch.long,device=device)
def features(x,s):
    hip=x[:,:,11:13].mean(-2)
    shoulder=x[:,:,5:7].mean(-2)
    span=norm(shoulder-hip).clamp(.024,.12)
    p=(x-hip.unsqueeze(2))/span.unsqueeze(2)
    pairs=[(5,6),(11,12),(1,2),(3,4),(0,3),(0,4),(5,11),(6,12),(11,13),(12,14),(13,15),(14,16),(5,7),(6,8),(7,9),(8,10)]
    a,b=zip(*pairs)
    diff=p.index_select(2,pair_index(p.device,a))-p.index_select(2,pair_index(p.device,b))
    # Only use weak perspective cues here. Absolute scale is recovered from torso span.
    feat=torch.cat([p.flatten(2),diff.flatten(2),norm(diff).squeeze(-1),(s-.8)*3,hip*3],-1)
    return feat,hip,span
class DetectorTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(101,128),nn.GELU(),nn.Linear(128,128))
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(128,128,3,padding=d,dilation=d,padding_mode='replicate'),nn.GELU(),nn.Dropout(.14),nn.Conv1d(128,128,1)) for d in (1,2,4))
        self.head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,43))
    def forward(self,x,s):
        f,h,l=features(x,s)
        a=self.stem(f).transpose(1,2)
        for block in self.blocks:a=a+block(a)
        y=self.head(a.transpose(1,2))
        return y,h,l
def rotation(y):
    a=F.normalize(y[...,:3],dim=-1)
    c=F.normalize(torch.linalg.cross(a,y[...,3:6]),dim=-1)
    b=torch.linalg.cross(c,a)
    return torch.stack([a,b,c],-1)
def train(steps=1900):
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision('high')
    ds=[sample(k,aug) for aug in (False,True) for k in (1,3)]
    m=DetectorTCN().to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.015,fused=DEVICE=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    B,T=32,25
    def rand(*shape):return torch.rand(*shape,device=DEVICE)
    swap=[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]
    gt_swap=[0,2,1,3,4,6,5,8,7,10,9,12,11,14,13,16,15]
    xflip=torch.tensor([-1,1],device=DEVICE)
    rflip=torch.tensor([1,-1,-1,-1,1,1],device=DEVICE)
    log=[]
    for step in range(steps):
        ds0=ds[step%4]
        idx=torch.randint(len(ds0[0])-T+1,(B,1),device=DEVICE)+torch.arange(T,device=DEVICE)
        if step%4>=2:
            # A different virtual yaw every 50 sampled frames. Never train across a cut.
            idx=torch.randint(len(ds0[0])//50,(B,1),device=DEVICE)*50+torch.randint(51-T,(B,1),device=DEVICE)+torch.arange(T,device=DEVICE)
        x,s,gt,r,d=[v[idx] for v in ds0]
        mask=rand(B,1,1)<.5
        x=torch.where(mask[...,None],x[:,:,swap]*xflip,x)
        gt=torch.where(mask[...,None],gt[:,:,gt_swap]*xflip,gt)
        s=torch.where(mask,s[:,:,swap],s)
        r=torch.where(mask,r*rflip,r)
        # Simulate imperfect crops, short hip occlusions and detector jitter.
        x=x+torch.randn_like(x)*.00038
        # Avoid predicting orientation from the absolute screen location.
        xoff=(rand(B,1,1,2)-.5)*.045
        x=x+xoff;gt=gt+xoff
        oc=(rand(B,1,1)<.22)&((torch.arange(T,device=DEVICE)[None,:,None]-rand(B,1,1)*T).abs()<3)
        x[:,:,11:13]+=oc[...,None]*torch.randn(B,1,2,2,device=DEVICE)*.003
        s[:,:,11:13]-=oc*.34
        y,h,l=m(x,s)
        target=((gt-h.unsqueeze(2))/l.unsqueeze(2))
        pos=target[:,:,11:13].mean(2)
        dr=y[:,:,:6]-r
        dc=y[:,:,6:8]-pos*10
        dz=y[:,:,8:9]-(d*l-.48)*10
        # Depth itself, rather than only the residual, must be temporally consistent.
        e=(.48+y[:,:,8:9]*.1)/l-d
        aux=y[:,:,9:]-target.flatten(2)
        loss=dr.abs().mean()*2+dc.abs().mean()*.42+dz.abs().mean()+.14*e.diff(dim=1).abs().mean()+.23*aux.abs().mean()+.4*dr.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if step==0 or (step+1)%100==0:
            row=(step+1,loss.item(),dr.abs().mean().item(),e.abs().mean().item())
            log.append(row);print(row,flush=True)
    torch.save({'model':m.state_dict(),'steps':steps,'clips':[1,3]},HERE/'detector_tcn.pt')
    with (HERE/'detector_loss.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['step','loss_batch','rot6_abs','depth_abs']);w.writerows(log)
def load_model():
    m=DetectorTCN()
    m.load_state_dict(torch.load(HERE/'detector_tcn.pt',map_location='cpu',weights_only=True)['model'])
    return m.eval()
def smooth(x,sigma):
    n=math.ceil(sigma*3)
    w=torch.arange(-n,n+1,dtype=x.dtype).div(sigma).square().mul(-.5).softmax(0)
    return F.conv1d(F.pad(x.T[:,None],(n,n),mode='replicate'),w[None,None])[:,0].T
@torch.inference_mode()
def infer(m,z,box):
    x=torch.tensor(ray(z[:,:,:2],box),dtype=torch.float32)
    s=torch.tensor(z[:,:,2],dtype=torch.float32)
    res=torch.zeros(len(s),9)
    for start in range(4):
        ix=slice(start,None,4)
        y,h,l=m(x[ix][None],s[ix][None])
        res[ix,:6]=y[0,:,:6]
        res[ix,6:8]=h[0]+l[0]*y[0,:,6:8]/10
        res[ix,8:9]=(.48+y[0,:,8:9]/10)/l[0]
    depth=smooth(res[:,8:9],6)
    xy=smooth(res[:,6:8],1.7)
    loc=torch.cat([xy*depth,depth],-1)/.105
    return (loc-loc[0]).numpy(),rotation(smooth(res[:,:6],1.65)).numpy()
if __name__=='__main__':train()

