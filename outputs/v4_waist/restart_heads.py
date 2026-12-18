"""Spatial and motion readouts. No datasets required for inference."""
import numpy as np,torch
from torch import nn
from scipy.ndimage import gaussian_filter1d
# Native grid coordinates. Crop matches the previous probe exactly.
modes={4:(True,4),16:(True,2),84:(False,2),64:(True,1),336:(False,1)}
def view(a,k):
 crop,r=modes[k]
 a=a.reshape(-1,24,14,a.shape[-1])
 if crop:a=a[:,8:16,4:12]
 if r>1:a=a.reshape(len(a),a.shape[1]//r,r,a.shape[2]//r,r,-1).mean((2,4),dtype=torch.float32)
 return a.reshape(len(a),k,-1)
class Grid(nn.Module):
 def __init__(self,k):
  super().__init__()
  coords=view(torch.stack(torch.meshgrid(torch.arange(24.),torch.arange(14.),indexing='ij'),-1),k)[0]
  centers=torch.tensor([[9.5,5.5],[9.5,9.5],[13.5,5.5],[13.5,9.5]])
  self.register_buffer('bias',-((coords[:,None]-centers[None])**2).sum(-1)/16)
  self.key=nn.Linear(768,4,bias=False)
  self.scale=nn.Parameter(torch.ones(4))
  self.register_buffer('smooth',torch.tensor(gaussian_filter1d(np.eye(60),3.375,axis=0,mode='nearest'),dtype=torch.float32))
  self.proj=nn.Sequential(nn.Linear(6144,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3))
  self.net=nn.Sequential(*[nn.Sequential(nn.Conv1d(128,128,3,padding=i,dilation=i),nn.GroupNorm(8,128),nn.GELU(),nn.Dropout(.2)) for i in [1,2,4]],nn.Conv1d(128,4,1))
 def forward(self,x,*,feature=None):
  # All keys are accessible. Soft position bias in physical patch coordinates.
  with torch.autocast('cuda',dtype=torch.float16):
   att=(self.key(x).float()+self.bias*self.scale).softmax(-2)
   z=(att.transpose(-1,-2)@x).float().flatten(2)
  mode=getattr(self,'variant',None)
  if mode in ('center','split'):
   static=z.mean(1,keepdim=True)
   z=z-static
   if mode=='split':
    z=z*(1+.5*self.gate(static).tanh())
  f=torch.cat([z,(z-self.smooth@z)*4],-1)
  h=self.proj(f)
  if feature=='pre':return h
  if feature=='late':return self.net[:-1](h.transpose(1,2)).transpose(1,2)
  raw=self.net(h.transpose(1,2)).transpose(1,2).reshape(len(x),240).sigmoid()
  if mode=='calibrate' and not self.training:
   return (raw+self.baseline(h)-raw.mean(1,keepdim=True)).clamp(0,1)
  return raw
 def baseline(self,h):
  return self.level(h.std(1,unbiased=False)).sigmoid()
class Track(nn.Module):
 """Keep grid positions separate through temporal mixing. No fixed attention centers."""
 def __init__(self):
  super().__init__()
  self.input=nn.Linear(768,64)
  self.ln=nn.LayerNorm(64)
  self.mix=nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Linear(96,72))
  y,x=torch.meshgrid(torch.linspace(-1,1,24),torch.linspace(-1,1,14),indexing='ij')
  self.register_buffer('xy',torch.stack([x,y,x*x,y*y],-1).reshape(336,4))
  self.location=nn.Linear(4,64)
  self.proj=nn.Sequential(nn.Linear(512,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.25))
  self.time=nn.ModuleList([nn.Sequential(nn.Conv1d(192,192,3,padding=i,dilation=i),nn.GroupNorm(12,192),nn.GELU(),nn.Dropout(.15),nn.Conv1d(192,192,1)) for i in [1,2,4,8]])
  self.out=nn.Sequential(nn.GroupNorm(12,192),nn.Conv1d(192,8,1))
 def forward(self,x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=self.ln(self.input(x)).bfloat16()
   d=v[:,1:]-v[:,:-1]
   a=torch.cat([v[:,:1]*0,d],1)
   b=torch.cat([d,v[:,:1]*0],1)
   z=self.mix(torch.cat([v+self.location(self.xy),a,b],-1))
   key=z[...,64:].float().softmax(2).transpose(2,3)
   tokens=(key@z[...,:64]).float().flatten(2)
  h=self.proj(tokens).transpose(1,2)
  for layer in self.time:h=h+layer(h)
  u=self.out(h).transpose(1,2).reshape(len(x),240,2)
  return torch.stack([u[...,0].sigmoid(),u[...,1].tanh()],-1)
variants=('center','split','calibrate')
def model(name):
 if name in variants:
  m=model('open');m.variant=name
  if name=='split':
   m.gate=nn.Sequential(nn.Linear(3072,32),nn.GELU(),nn.Linear(32,3072))
   nn.init.zeros_(m.gate[-1].weight);nn.init.zeros_(m.gate[-1].bias)
  if name=='calibrate':
   m.level=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
   nn.init.constant_(m.level[-1].bias,-2.)
  return m
 if name in ['plain','weighted','open']:
  m=Grid(336)
  if name=='open':m.bias.zero_()
  return m
 return Track()
