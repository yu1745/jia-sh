from pathlib import Path
import math,json,time,sys
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'verbs';D=W/'lexicon'
torch.set_num_threads(3)
torch.set_float32_matmul_precision('high')
def bank(split):
 # Read joint observations only. Never read mechanical six-axis labels.
 x=np.load(D/(split+'.npy'),mmap_mode='r')
 return torch.from_numpy(x[:,:,:51].copy()).view(-1,120,17,3).cuda()
def view(x,mid,mode='train'):
 b=len(x);dev=x.device
 def rand(*shape):return torch.rand((b,*shape),device=dev)*2-1
 t=torch.linspace(-1,1,24,device=dev)[None]
 aug=mode=='train'
 if aug or mode=='rhythm':t=t+.26*rand(1)*(1-t.square())+.09*rand(1)*torch.sin(math.pi*t)
 rate=1+.39*rand(1) if aug else {'slow':.6,'fast':1.5}.get(mode,1.)
 u=(mid[:,None]+(rand(1)*2.5 if aug else 0)+23.5*t*rate).clamp(0,118.999)
 i=u.long(); ix=torch.arange(b,device=dev)[:,None]
 a=torch.lerp(x[ix,i],x[ix,i+1],(u-i)[:,:,None,None])
 if aug or mode=='body':
  # Change bone lengths with limb chains, preserving shoulder and hip anchors.
  r=1+.2*rand(1,17,1)
  v=list(a.unbind(2))
  for j,k in [(7,5),(8,6),(9,7),(10,8),(13,11),(14,12),(15,13),(16,14)]:v[j]=v[k]+(a[:,:,j]-a[:,:,k])*r[:,:,j]
  a=torch.stack(v,2)
  a=a*(1+.12*rand(1,1,3))
 mean=a.mean(1,True)
 if aug or mode=='amp':
  amp=(1+.42*rand(1,1,1)) if aug else .5
  a=mean+(a-mean)*amp
 if aug or mode=='noise':
  noise=F.interpolate(rand(51,5),size=24,mode='linear',align_corners=True).transpose(1,2).reshape_as(a)
  a=a+noise*.018
 return a
def signal(a):
 # Torso-relative joint motion and global centroid displacement. Discard static postures.
 c=(a[:,:,5:7].mean(2)+a[:,:,11:13].mean(2))*.5
 z=torch.cat([a[:,:,:1]-c[:,:,None],a[:,:,3:]-c[:,:,None],c[:,:,None]],2)
 h=z-z.mean(1,True)
 h=h/(h.square().mean((1,2,3),keepdim=True)+.0001).sqrt()
 return torch.cat([h,torch.diff(h,dim=1,prepend=h[:,:1])*2],2).flatten(2)
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.conv=nn.Sequential(nn.Conv1d(96,128,3,padding=1),nn.GroupNorm(8,128),nn.GELU(),nn.Conv1d(128,128,3,2,1))
  self.time=nn.Parameter(torch.randn(1,12,128)*.05)
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(128,4,256,.05,'gelu',batch_first=True,norm_first=True) for i in range(3)])
  self.head=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,256),nn.GELU(),nn.Linear(256,96))
 def forward(self,a):
  x=signal(a)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=self.conv(x.transpose(1,2)).transpose(1,2)+self.time
   v=self.blocks(v).view(len(x),4,3,128).mean(2)
   f=self.head(v.flatten(1))
  return F.normalize(f.float(),dim=-1)
def train(steps=3600,B=192):
 torch.manual_seed(374);x=bank('train');net=Net().cuda()
 torch.save(net.state_dict(),H/'initial.pt')
 lr=torch.tensor(.0001,device='cuda')
 opt=torch.optim.AdamW(net.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.025)
 labels=torch.arange(B,device='cuda')
 stats=torch.zeros(3,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  a=x[torch.randint(len(x),(B,),device='cuda')]
  mid=40+39*torch.rand(B,device='cuda')
  a1=view(a,mid);a2=view(a,mid)
  p,q,r=net(torch.cat([a1,a2,a2.flip(1)])).chunk(3)
  sim=p@q.T;rev=p@r.T
  loss=(F.cross_entropy(torch.cat([sim,rev],1)/.085,labels)+F.cross_entropy(sim.T/.085,labels))/2
  loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step()
  stats.add_(torch.stack([loss.detach(),(sim.argmax(1)==labels).float().mean(),(sim.diag()>rev.diag()).float().mean()]))
 start=time.time()
 for i in range(steps):
  lr.fill_(.00045*min((i+1)/180,1)*(.08+.92*math.cos(math.pi*i/steps/2)**2))
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  if (i+1)%200==0:
   print(i+1,(stats/200).tolist(),time.time()-start,flush=True)
   assert stats.isfinite().all()
   stats.zero_()
  if (i+1) in (1200,steps):torch.save(net.state_dict(),H/f'encoder{i+1}.pt')
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):train()

