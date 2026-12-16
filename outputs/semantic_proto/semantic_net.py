"""Frozen V-JEPA -> contextual semantic tokens -> signed rules + circular hip heading."""
from pathlib import Path
import math,sys,copy,time,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'work'
P=W/'semantic_proto'
J=HERE.parent/'jepa'
U=W/'jepa/probe'
sys.path.insert(0,str(J))
from probe_train import Grid,Block
torch.set_num_threads(3)
N,D=1764,1806
cfg=json.loads((HERE/'seeds_v2.json').read_text(encoding='utf8'))
mix=np.asarray([r['mix'] for r in cfg['rules'].values()],dtype='f')
scale=[1.,1.,1.,48.,85.]
def target(y):
    return torch.cat([y[...,15:18],y[...,18:19]/48,y[...,19:20]/85,y[...,20:].deg2rad().sin(),y[...,20:].deg2rad().cos()],-1)
def decode(x,matrix):
    m=x[...,:13]@matrix
    s,c=F.normalize(x[...,13:15],dim=-1,eps=1e-5).unbind(-1)
    f,l,z,r,p,w=m.unbind(-1)
    a=w.deg2rad()
    pos=torch.stack([f*c-l*s,f*s+l*c,z,r/48,p/85],-1).clamp(-1,1)
    return torch.cat([pos,(s*a.cos()+c*a.sin()).unsqueeze(-1),(c*a.cos()-s*a.sin()).unsqueeze(-1)],-1)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(768))
        self.register_buffer('inv',torch.ones(768))
        self.register_buffer('mix',torch.tensor(mix))
        self.spatial=nn.Sequential(Grid(768),nn.Linear(1152,160),nn.LayerNorm(160),nn.GELU())
        self.local=nn.Sequential(*[Block(160,d) for d in (1,2,4)])
        self.pos=nn.Parameter(torch.randn(1,60,160)*.03)
        self.mask=nn.Parameter(torch.randn(1,1,160)*.03)
        self.transformer=nn.Sequential(*[nn.TransformerEncoderLayer(160,5,480,.08,'gelu',batch_first=True,norm_first=True) for i in range(2)])
        self.token=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,96),nn.LayerNorm(96))
        self.actions=nn.Sequential(nn.Linear(96,160),nn.GELU(),nn.Linear(160,60))
        self.restore=nn.Linear(96,160)
        # Reconstruct a fixed projection of time-centered, spatially pooled V-JEPA features.
        self.register_buffer('projection',torch.linalg.qr(torch.randn(768,160))[0])
    def forward(self,x,hide=None):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=(x.float()-self.mean)*self.inv
            if hide is not None:
                # Apply the mask before temporal differences. No VMD data in this objective.
                rec=raw.mean(2)
                rec=F.normalize(((rec-rec.mean(1,keepdim=True))@self.projection).float(),dim=-1)
                raw=raw.masked_fill(hide[:,:,None,None],0)
            h=self.spatial(raw)
            if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
            z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
            raw_action=self.actions(z).reshape(-1,240,15).float()
            loss=0.
            if hide is not None:
                e=1-(F.normalize(self.restore(z).float(),dim=-1)*rec).sum(-1)
                loss=(e*hide).sum()/hide.sum().clamp_min(1)
        return raw_action,loss

def objective(m,x,y,mask):
    q,ssl=m(x,mask)
    a,t=decode(q,m.mix),target(y)
    goal=y[:,:,:13]
    strength=goal.abs()
    rule=((q[:,:,:13]-goal).square()*(1+3.0*strength)).mean()
    base=(q[:,:,13:15]-y[:,:,13:15]).square().mean()
    e=a-t
    axes=(e.square()*(1+1.4*t.abs())).mean()
    change=e.diff(dim=1).abs().mean()
    return torch.stack([rule,base,axes,change,ssl])
def quality(x,y):
    # All frames; independent of the test set. Yaw always evaluated on the circle.
    e=(x-target(y)).abs()
    rot=torch.atan2(x[:,:,5],x[:,:,6]).rad2deg()
    yaw=((rot-y[:,:,20]+180)%360-180).abs().mean()
    return torch.stack([e[:,:,:3].mean(),e[:,:,3].mean()*48,e[:,:,4].mean()*85,yaw,e.mean()])
def restore():
    m=Model()
    m.load_state_dict(torch.load(HERE/'best.pt',map_location='cpu',weights_only=True))
    return m.eval().cuda()
def read(rows):
    x=torch.empty((len(rows),60,84,768),dtype=torch.float16)
    for i,k in enumerate(rows):
        x[i].copy_(torch.from_numpy(np.load(U/f'vj{k}.npy')).view(60,84,768))
    return x
