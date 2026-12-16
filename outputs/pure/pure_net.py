from pathlib import Path
import numpy as np, torch, hashlib
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
W=ROOT.parents[1]/'work';P=W/'sixh'
from torchvision.models import resnet18
Q=W/'pure'
class Pure(nn.Module):
 def __init__(self,pre=True):
  super().__init__()
  net=resnet18(weights=None)
  if pre:
   from safetensors.torch import load_file
   f=P/'r18.safetensors'
   assert hashlib.sha256(f.read_bytes()).hexdigest()=='80c49dee3da4822c009c5a7fe591e9223c5a2cfcf95a4067ca4dfb5a7b89c612'
   net.load_state_dict(load_file(str(f)))
  self.encoder=nn.Sequential(*list(net.children())[:7])
  self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
  self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
  def conv(a,b,k=3,s=1,p=1):return nn.Sequential(nn.Conv2d(a,b,k,s,p,bias=False),nn.BatchNorm2d(b),nn.SiLU())
  self.rgbmotion=nn.Sequential(conv(12,48,4,4,0),conv(48,64,3,2),conv(64,64))
  self.fuse=nn.Sequential(conv(448,128,1,1,0),conv(128,96,3,2),conv(96,48),nn.AvgPool2d(2))
  self.project=nn.Sequential(nn.Linear(48*6*3,256),nn.LayerNorm(256),nn.GELU())
  self.temporal=nn.Sequential(nn.Conv1d(256,256,5,padding=2),nn.GroupNorm(16,256),nn.GELU(),nn.Conv1d(256,256,3,padding=1))
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(256,8,768,.05,'gelu',batch_first=True,norm_first=True) for i in range(4)])
  self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32))
 def features(self,x):
  b,t=x.shape[:2]
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=x.flatten(0,1).permute(0,3,1,2)
   image=((v[:,3:6]+v[:,6:9])*.25+.5-self.mean)/self.std
   a=image
   for i in range(6):a=self.encoder[i](a)
   deep=F.interpolate(self.encoder[6](a),scale_factor=2,mode='nearest')
   motion=self.rgbmotion(torch.cat([v[:,:3],(v[:,3:]-v[:,:9])*4],1))
   fused=self.fuse(torch.cat([a,deep,motion],1))
   h=self.project(fused.reshape(b,t,-1))
   z=h+self.temporal(h.transpose(1,2)).transpose(1,2)
   return h,self.blocks(z)
 def forward(self,x):
  _,context=self.features(x)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   return self.head(context).float()
def create(name=None):
 m=Pure(name is None)
 if name:m.load_state_dict(torch.load(ROOT/(name+'.pt'),map_location='cpu',weights_only=True)['state'])
 return m.cuda().to(memory_format=torch.channels_last)
def packed(a):
 return np.pad(a,((0,0),(0,0),(2,2),(0,0)),constant_values=127).reshape(60,4,192,112,3).transpose(0,2,3,1,4).reshape(60,192,112,12)
