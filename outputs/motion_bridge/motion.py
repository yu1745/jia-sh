"""Only directions and short-time changes are learned. COCO 5..16, x right y up z toward camera."""
from pathlib import Path
import numpy as np, torch, math, json, time, sys
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'work'
P=W/'motion_bridge'
P.mkdir(exist_ok=True,parents=True)
JOBS=json.loads((W/'semantic_proto/jobs.json').read_text())
D='cuda'
def directions(j):
    a=j[:,:,:2].mean(2,keepdim=True)-j[:,:,6:8].mean(2,keepdim=True)
    b=torch.cat([j[:,:,2:6]-j[:,:,:4],j[:,:,8:12]-j[:,:,6:10],j[:,:,:1]-j[:,:,1:2],j[:,:,6:7]-j[:,:,7:8],a],2)
    return F.normalize(b,dim=-1,eps=1e-5)
def rotate(j,a):
    x,y,z=j.unbind(-1)
    c,s=a.cos(),a.sin()
    return torch.stack([x*c+z*s,y,z*c-x*s],-1)
def semantic_motion():
    out=[]
    for c in JOBS[:1871]:
        k=c['id'];f=c['start']
        j=np.memmap(W/f'sixh/motion/{k}.bin','f','r').reshape(-1,17,3)[f:f+240,5:]
        out.append(j*np.float32([1,1,-1]))
    a=-torch.tensor([c['theta'] for c in JOBS[:1871]],device=D)[:,None,None]
    return rotate(torch.tensor(np.stack(out),device=D),a)
def loadbank(split):
    src=np.load(W/f'lexicon/{split}.npy',mmap_mode='r')
    ids=np.load(W/f'lexicon/{split}_ids.npy')
    good=(np.diff(ids[:,0])==0)&(np.diff(ids[:,1])==120)&(np.linalg.norm(src[1:,0,51:54]-src[:-1,-1,51:54],axis=1)<=.15)
    bounds=np.r_[0,np.flatnonzero(~good)+1,len(ids)]
    starts=np.concatenate([np.arange(i*120,(j-2)*120+1,8 if split=='train' else 240,dtype='i')
                        for i,j in zip(bounds,bounds[1:]) if j>=i+2])
    if split=='train':
        starts=starts[~np.isin(ids[starts//120,0],[c['id'] for c in JOBS[1764:]])]
    print(split,'motions',len(np.unique(ids[starts//120,0])),'windows',len(starts),flush=True)
    j=src[:,:,15:51].reshape(-1,12,3).astype(np.float16)
    j[:,:,2]*=-1
    assert np.isfinite(j).all()
    return torch.tensor(j,device=D),torch.tensor(starts,device=D,dtype=torch.long)
def sample(bank,n):
    j,st=bank
    f=st[torch.randint(len(st),(n,1),device=D)]+torch.arange(240,device=D)
    return j[f].float()
def project(j,rough=False):
    n=len(j)
    def r(*shape):return torch.rand((n,)+shape,device=j.device)
    j=j-j[:,:,6:8].mean((1,2),keepdim=True)
    x,y,z=j.unbind(-1)
    d=3.+r(1,1)*5.
    a=(r(1,1)-.5)*.32
    u=x+(r(1,1)-.5)*.4
    v=y*a.cos()-z*a.sin()+(r(1,1)-.5)*.5
    dep=d-z*a.cos()-y*a.sin()
    xy=torch.stack([u,v],-1)*(d/dep.clamp_min(1.0))[...,None]
    conf=torch.ones_like(x)
    if rough:
        xy=xy+torch.randn_like(xy)*(.003+.026*r(1,1,1))
        # Structured limb dropouts and occasional low-confidence swaps.
        miss=(r(10,12)<.065).repeat_interleave(24,1)
        knee=(r(1,1)<.22)&(torch.arange(12,device=j.device)[None,None,:]>=8)
        miss=miss|knee
        conf=(.53+.47*r(240,12)).masked_fill(miss,0.)
        flip=(r(20,6)<.035).repeat_interleave(12,1).repeat_interleave(2,2)
        xy=torch.where(flip[...,None],xy.reshape(n,240,6,2,2).flip(3).reshape_as(xy),xy)
        conf=torch.where(flip,conf*.54,conf)
    return inputs2(xy,conf)
def inputs2(xy,c):
    c=c.clamp(0,1)
    ok=c>.26
    torso=torch.cat([xy[:,:,:2],xy[:,:,6:8]],2)
    wt=torch.cat([ok[:,:,:2],ok[:,:,6:8]],2).unsqueeze(-1).float()
    origin=(torso*wt).sum(2,keepdim=True)/wt.sum(2,keepdim=True).clamp_min(1)
    # Shared scale across the full clip preserves the effect of bending.
    dist=(torso[:,:,:2]-torso[:,:,2:]).norm(dim=-1)
    valid=(wt[:,:,:2]*wt[:,:,2:]).squeeze(-1)
    scale=(dist*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
    v=((xy-origin)/scale[:,None,None,None].clamp_min(.001)).clamp(-4,4)
    return torch.cat([v*ok[...,None],c[...,None]],-1).flatten(2)
def change(x):
    return torch.cat([x[:,:1]*0,x[:,1:]-x[:,:-1]],1)
def hide3(y):
    n=len(y)
    t=torch.rand(n,12,1,device=D)<.18
    limb=torch.rand(n,12,11,device=D)<.12
    return (t|limb).repeat_interleave(20,1)
class Encoder(nn.Module):
    def __init__(self,channels=44,width=128,dim=48):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(channels*4,width),nn.LayerNorm(width),nn.GELU())
        self.pos=nn.Parameter(torch.randn(1,60,width)*.02)
        self.conv=nn.Sequential(nn.Conv1d(width,width,5,padding=2),nn.GELU(),nn.Conv1d(width,width,3,padding=1))
        self.attn=nn.Sequential(*[nn.TransformerEncoderLayer(width,4,width*3,.05,'gelu',batch_first=True,norm_first=True) for _ in range(3)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,dim),nn.LayerNorm(dim,elementwise_affine=False))
    def forward(self,x):
        z=self.inp(x.reshape(len(x),60,-1))+self.pos
        z=z+self.conv(z.transpose(1,2)).transpose(1,2)
        return self.out(self.attn(z)).float()
class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Encoder()
        self.head=nn.Sequential(nn.Linear(48,192),nn.GELU(),nn.Linear(192,4*33))
    def tokens(self,y,mask=None):
        if mask is None:mask=torch.zeros_like(y[...,0],dtype=torch.bool)
        x=torch.cat([y.masked_fill(mask[...,None],0),mask[...,None].float()],-1)
        return self.encoder(x)
    def decode(self,z):
        return self.head(z).float().reshape(len(z),240,11,3)
def frozen(path):
    net=Teacher().cuda()
    net.load_state_dict(torch.load(HERE/path,weights_only=True))
    return net.requires_grad_(False).eval()
def alignment(z,q):
    return (z-q).square().mean()+.35*(change(z)-change(q)).square().mean()
def loss3(pred,d):
    return (pred-d).square().mean()+.6*(pred[:,4:]-pred[:,:-4]-d[:,4:]+d[:,:-4]).square().mean()
def angles(y,t):
    return (F.normalize(y,dim=-1)*F.normalize(t,dim=-1)).sum(-1).clamp(-1,1).acos().rad2deg()
def judge(y,d):
    a=angles(y,d)
    return torch.stack([a.mean(),a[:,:,:4].mean(),a[:,:,4:8].mean(),a[:,:,8:].mean(),(y[...,2]-d[...,2]).abs().mean()])
def load2(path):
    model=Encoder(36).cuda()
    model.load_state_dict(torch.load(HERE/path,weights_only=True))
    return model.requires_grad_(False).eval()
