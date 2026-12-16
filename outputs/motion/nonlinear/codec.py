"""Continuous 4-frame reconstruction and 48-frame contrastive descriptors."""
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(204))
        self.register_buffer('basis',torch.zeros(204,96))
        def residual(a,b):
            m=nn.Sequential(nn.Linear(a,192),nn.SiLU(),nn.Linear(192,b))
            nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
            return m
        self.enc=residual(204,96)
        self.dec=residual(96,204)
        self.frame=nn.Sequential(nn.Linear(96,192),nn.GELU(),nn.Linear(192,96),nn.LayerNorm(96))
        self.pool=nn.Sequential(nn.Linear(3*96,192),nn.GELU(),nn.Linear(192,96))
    def encode(self,x):
        a=x-self.mean
        return a@self.basis+self.enc(a*3)*.008
    def decode(self,z):
        return z@self.basis.T+self.mean+self.dec(z*2)*.008
    def descriptor(self,z):
        f=self.frame(z).reshape(-1,3,4,96).mean(2)
        return F.normalize(self.pool(f.flatten(1)),dim=-1)
def load(name='joint',device='cpu'):
    m=Codec()
    m.load_state_dict(torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True))
    return m.to(device).eval()
@torch.no_grad()
def embed(m,j):
    """N x 17 x 3 metres at 30 Hz. Clip descriptors start every 12 frames."""
    j=torch.as_tensor(j,dtype=torch.float32,device=m.mean.device)
    n=len(j)
    assert n>0 and j.shape[1:]==(17,3)
    j=torch.cat([j,j[-1:].expand((-n)%4,-1,-1)])
    c=(j[:,5:7].mean(1)+j[:,11:13].mean(1))*.5
    z=m.encode((j-c[:,None]).reshape(-1,204))
    v=torch.diff(c,dim=0,prepend=c[:1]).reshape(-1,12)*30
    starts=torch.arange(0,max(n-47,0),12,device=j.device)
    ix=starts[:,None]//4+torch.arange(12,device=j.device)
    desc=m.descriptor(z[ix]) if len(ix) else z.new_empty((0,96))
    return dict(pose=z,velocity=v,origin=c[0],frames=torch.tensor(n),descriptor=desc,start=starts)
@torch.no_grad()
def reconstruct(m,tokens):
    get=lambda k:torch.as_tensor(tokens[k],device=m.mean.device)
    x=m.decode(get('pose')).reshape(-1,17,3)
    c=get('velocity').reshape(-1,3).cumsum(0)/30+get('origin')
    return (x+c[:,None])[:int(tokens['frames'])]
