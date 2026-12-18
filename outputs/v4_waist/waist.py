from pathlib import Path
import numpy as np,sys,json
HERE=Path(__file__).resolve().parent
P=HERE.parents[1]/'work/semantic_v4'
CACHE=HERE.parents[1]/'cache/v4_waist'
sys.path.insert(0,str(HERE.parent/'semantic_v4'))
from isolation import cfg,K
from network import Model as Original, torch, read, J, math, time, copy, names, mix, decode, quality, target
from torch import nn
import torch.nn.functional as F
extra=['pelvis_pitch','lumbar_flexion','hip_push_back','chest_projection']
class Model(Original):
 def __init__(self):
  super().__init__()
  self.actions[-1]=nn.Linear(160,4*38)
 def forward(self,x,hide=None):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   raw=(x.float()-self.mean)*self.inv
   if hide is not None:
    rec=raw.mean(2)
    rec=F.normalize(((rec-rec.mean(1,keepdim=True))@self.projection).float(),dim=-1)
    raw=raw.masked_fill(hide[:,:,None,None],0)
   h=self.spatial(raw)
   if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
   z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
   q=self.actions(z).reshape(-1,240,38).float()
   loss=0.
   if hide is not None:
    e=1-(F.normalize(self.restore(z).float(),dim=-1)*rec).sum(-1)
    loss=(e*hide).sum()/hide.sum().clamp_min(1)
  return q,loss
def objective(m,x,y,mask):
 q,ssl=m(x,mask)
 e=decode(q,m.mix)-target(y[:,:,:40])
 old=y[:,:,:32];new=y[:,:,40:44]
 a=((q[:,:,:32]-old).square()*(1+3*old.abs())).mean()
 b=((q[:,:,34:]-new).square()*(1+5*new.abs())*y[:,:,44:48]).mean()
 base=(q[:,:,32:34]-y[:,:,32:34]).square().mean()
 return torch.stack([a+.25*b,base,(e.square()*(1+1.4*target(y[:,:,:40]).abs())).mean(),e.diff(dim=1).abs().mean(),ssl])
def labels(data):
 z=np.load(CACHE/'scores.npz')['x']
 assert len(z)==len(data['labels']) and np.isfinite(z).all() and abs(z).max()<=1.00001
 w=np.ones_like(z)
 for i,k in [(184,1),(722,2),(947,3)]:
  assert i<int(data['train_end'])
  w[i,:,k]=0
 return np.concatenate([data['labels'],z,w],2).astype('f')
