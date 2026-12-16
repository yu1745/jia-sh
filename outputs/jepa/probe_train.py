from pathlib import Path
import numpy as np,json,sys,math,time,copy,torch
from torch import nn
import torch.nn.functional as F
J=Path(__file__).resolve().parent
P=J.parents[1]/'work/jepa';U=P/'probe';L=J/'probe';T=P/'followup'
N=1764;D=1806;steps=1500;bs=16
seeds=[203,517,941]
torch.set_num_threads(3)
def head_weights(n):
 path,key=(J/'stride/k6_space.pt','a.head.') if n=='k6_space' else (J.parent/'axes32/joint/e2e/encoder.pt','head.')
 ck=torch.load(path,map_location='cpu',weights_only=True)['state']
 return [ck[key+s] for s in ['0.weight','0.bias','1.weight','1.bias']]
def data(n,part):
 if part in ('axial','ordered'):part='map'
 if part=='grid':part='native'
 path=U/f'{n}_{part}.npy'
 if part=='native' and n=='k6_space':
  x=np.empty((2001,60,84*768),dtype='f2')
  for i,j in enumerate(list(range(237,2001))+list(range(237))):
   x[i]=np.load(U/f'vj{j}.npy').reshape(60,-1)
  return torch.from_numpy(x)
 if part in ['ln','linear','null','joint','adapt','fresh','pca32']:
  h=torch.from_numpy(np.load(U/f'{n}_hidden.npy')).float()
  w,b,r,t=head_weights(n)
  h=F.layer_norm(h,(256,),w,b)
  v=h@r.T+t
  token=torch.from_numpy(np.load(U/f'{n}_token.npy')).float()
  cos=F.cosine_similarity(v,token,dim=-1).mean().item()
  print(n,part,'reprojection',cos,flush=True)
  assert cos>.999
  if part in ('ln','adapt','fresh'):return h.half()
  if part=='pca32':
   center=h[:N].mean((0,1));flat=h[:N].flatten(0,1)-center
   return ((h-center)@torch.linalg.eigh(flat.T@flat)[1][:,-32:]).half()
  if part=='linear':return v.half()
  q=torch.linalg.qr(r.T,mode='complete')[0][:,32:]
  z=h@q
  if part=='null':return z.half()
  return torch.cat([token,z],-1).half()
 return torch.from_numpy(np.load(path))
def truth():
 y=torch.from_numpy(np.load(T/'targets.npy')).cuda()
 f=torch.stack([-y[:,:,5],y[:,:,11]],-1)
 valid=(f.norm(dim=-1)>.25).float()
 return torch.cat([F.normalize(f,dim=-1),valid[...,None],-y[:,:,2:3]],2)
class Block(nn.Module):
 def __init__(self,w,d):
  super().__init__()
  self.block=nn.Sequential(nn.GroupNorm(8,w),nn.Conv1d(w,w,3,padding=d,dilation=d),nn.GELU(),nn.Dropout(.08),nn.Conv1d(w,w,1))
 def forward(self,x):return x+self.block(x)
class Grid(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.channels=nn.Sequential(nn.Linear(d,32),nn.LayerNorm(32),nn.GELU())
  self.spatial=nn.Sequential(nn.Conv2d(64,48,3,2,1,bias=False),nn.GroupNorm(6,48),nn.GELU())
 def forward(self,x):
  v=self.channels(x)
  d=v.diff(dim=1,prepend=v[:,:1])
  x=torch.cat([v,d],-1).view(-1,12,7,64).permute(0,3,1,2)
  return self.spatial(x).reshape(len(v),60,1152)
class Axial(nn.Module):
 """Keep 24 tokens per time step during factorized spatial and temporal attention."""
 def __init__(self,ordered=False):
  super().__init__()
  self.up=nn.Linear(48,64)
  self.xy=nn.Parameter(torch.randn(1,1,24,64)*.08)
  self.ts=nn.Parameter(torch.randn(1,60,1,64)*.04)
  def layer():return nn.TransformerEncoderLayer(64,2,192,.05,'gelu',batch_first=True,norm_first=True)
  self.spatial=layer()
  self.temporal=layer()
  self.ordered=ordered
  self.pool=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,18 if ordered else 4))
  self.out=nn.Sequential(nn.Linear(432 if ordered else 256,128),nn.LayerNorm(128),nn.GELU())
 def forward(self,x):
  b=x.size(0)
  x=x.reshape(b,60,48,24).transpose(2,3)
  a=self.up(x)+self.xy+self.ts
  z=self.spatial(a.reshape(b*60,24,64)).reshape(b,60,24,64)
  z=self.temporal(z.transpose(1,2).reshape(b*24,60,64)).reshape(b,24,60,64).transpose(1,2)
  if self.ordered:return self.out(self.pool(z).flatten(2))
  w=self.pool(z).transpose(2,3).softmax(-1)
  return self.out((w@z).flatten(2))
class Probe(nn.Module):
 def __init__(self,mu,inv,native,w=128):
  super().__init__()
  self.register_buffer('mu',mu);self.register_buffer('inv',inv)
  self.native=native
  self.bottleneck=None
  self.feat=nn.Sequential(nn.Linear(1152,w),nn.LayerNorm(w),nn.GELU())
  self.mix=nn.Sequential(*[Block(w,d) for d in [1,2,4,8]])
  self.time=nn.Parameter(torch.randn(1,60,w)*.02)
  self.ctx=nn.Sequential(*[nn.TransformerEncoderLayer(w,4,384,.08,'gelu',batch_first=True,norm_first=True) for i in range(2)])
  self.yaw=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,8))
  self.depth=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,4))
  nn.init.normal_(self.depth[1].weight,std=.01)
  nn.init.zeros_(self.depth[1].bias)
  if native:self.space=nn.Sequential(nn.Linear(mu.numel(),12),nn.LayerNorm(12),nn.GELU())
  dim=1008 if native else mu.numel()
  # Isometric feature embedding, scaled to preserve RMS. No trainable dimension reduction.
  if dim<1152:
   g=torch.Generator().manual_seed(666)
   basis=torch.linalg.qr(torch.randn(1152,dim,generator=g))[0].T.contiguous()*math.sqrt(1152/dim)
  else:basis=torch.empty(0)
  self.register_buffer('basis',basis.bfloat16())
 def forward(self,x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   if self.native:x=x.view(x.shape[0],60,84,-1)
   if self.bottleneck is not None:x=F.normalize(self.bottleneck(x).float(),dim=-1)
   x=(x.float()-self.mu)*self.inv
   if self.native:x=self.space(x).flatten(2)
   if self.basis.numel():x=x@self.basis
   v=self.feat(x)
   z=self.ctx(self.mix(v.transpose(1,2)).transpose(1,2)+self.time)
   a=self.yaw(z).float().view(len(x),240,2)
   delta=self.depth(z).float().view(len(x),240)*.025
   p=delta.cumsum(1)
   return torch.cat([a,(p-p[:,:1])[:,:,None]],-1)
def loss(v,y):
 a=v[:,:,:2];valid=y[:,:,2];p=v[:,:,2];g=y[:,:,3]
 da=(a-y[:,:,:2]).square().sum(-1)
 err=p-g
 return (da*valid).mean()+.55*err.abs().mean()+12*err.diff(dim=1).abs().mean()+1.6*(err[:,15:]-err[:,:-15]).abs().mean()
def run(n,part):
 assert (U/f'{n}.ready').exists()
 start=time.time()
 x=data(n,part);native=part in ('native','grid')
 assert len(x)==2001
 channels=x.size(-1)//84 if native else x.size(-1)
 # Train-only population moments in bounded RAM.
 sums=torch.zeros(channels,dtype=torch.double);ss=sums.clone();num=0
 for a in x[:N].split(16):
  a=a.reshape(-1,channels).float()
  sums+=a.sum(0);ss+=a.square().sum(0);num+=len(a)
 mu=(sums/num).float();inv=(ss/num-mu.double().square()).clamp_min(1e-6).rsqrt().float().clamp_max(100)
 assert torch.isfinite(mu+inv).all()
 print('ready',n,part,x.shape,time.time()-start,flush=True)
 y=truth()
 if not native:x=x.cuda()
 for seed in seeds:
  tag=f'{n}_{part}_{seed}'
  if (L/(tag+'.npz')).exists():continue
  torch.manual_seed(seed)
  if part in ('adapt','fresh'):
   with torch.no_grad():
    linear=nn.Linear(256,32)
    if part=='adapt':
     _,_,r,t=head_weights(n);linear.weight.copy_(r);linear.bias.copy_(t)
    train_features=F.normalize(F.linear(x[:N].float(),linear.weight.cuda(),linear.bias.cuda()),dim=-1)
    std,mean=torch.std_mean(train_features,dim=(0,1),unbiased=False)
    del train_features
   torch.manual_seed(seed)
   m=Probe(mean.cpu(),std.reciprocal().cpu(),False)
   m.bottleneck=linear
   m=m.cuda()
  else:m=Probe(mu,inv,native).cuda()
  if part in ('axial','ordered'):m.feat=Axial(part=='ordered').cuda()
  if part=='grid':
   m.space=Grid(channels).cuda()
   m.basis=torch.empty(0,device='cuda')
  ema=copy.deepcopy(m).requires_grad_(False).eval()
  src=[t.detach() for t in m.parameters()];dst=list(ema.parameters())
  opt=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.00001,device='cuda'),weight_decay=.02,fused=True,capturable=True)
  stat=torch.zeros(1,device='cuda')
  ids=torch.zeros(bs,dtype=torch.long,device='cuda')
  if native:
   slots=[torch.empty_like(x[:bs],pin_memory=True) for _ in range(3)]
   fences=[torch.cuda.Event() for s in slots]
   buf=torch.empty_like(x[:bs],device='cuda')
  def step():
   opt.zero_grad(set_to_none=True)
   v=m(buf if native else x[ids]);val=loss(v,y[ids])
   val.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step();stat.add_(val.detach())
  @torch.no_grad()
  def predict(a):
   return torch.cat([ema(b.cuda()) for b in a.split(bs)])
  torch.manual_seed(seed+7)
  rng=np.random.default_rng(seed)
  order=np.concatenate([rng.permutation(N) for _ in range(steps*bs//N+1)])[:steps*bs].reshape(-1,bs)
  log=[];t=time.time()
  for i,ix in enumerate(order):
   ids.copy_(torch.from_numpy(ix))
   if native:
    j=i%3;fences[j].synchronize()
    torch.index_select(x,0,torch.from_numpy(ix),out=slots[j])
    buf.copy_(slots[j],non_blocking=True);fences[j].record()
   lr=.00042*min(1,(i+1)/100)*(.05+.95*math.cos(math.pi*i/steps/2)**2)
   opt.param_groups[0]['lr'].fill_(lr)
   if i<12:step()
   else:
    if i==12:
     graph=torch.cuda.CUDAGraph()
     with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
    graph.replay()
   if (i+1)%5==0:torch._foreach_lerp_(dst,src,max(5/(i+1),.1))
   if (i+1)%250==0:
    val=predict(x[N:D]);g=y[N:D]
    dev=loss(val,g).item()
    ang=torch.acos((F.normalize(val[:,:,:2],dim=-1)*g[:,:,:2]).sum(-1).clamp(-1,1)).rad2deg()
    row=dict(step=i+1,train=stat.item()/250,dev=dev,yaw=(ang*g[:,:,2]).sum().item()/g[:,:,2].sum().item(),mm=1000*(val[:,:,2]-g[:,:,3]).abs().mean().item())
    assert np.isfinite(list(row.values())).all()
    log.append(row);stat.zero_()
    if i in (249,1499):print(tag,i+1,round(row['yaw'],2),round(row['mm'],2),round(time.time()-t,1),flush=True)
  out=predict(x[N:]).cpu().numpy()
  assert np.isfinite(out).all()
  torch.save(ema.state_dict(),L/(tag+'.pt'))
  (L/(tag+'.json')).write_text(json.dumps(dict(width=channels,params=sum(p.numel() for p in m.parameters()),seed=seed,history=log),indent=2))
  np.savez(L/(tag+'.npz'),pred=out)
  del graph,ema,m,opt,src,dst
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):
  for key in sys.argv[1:]:
   n,part=key.split(':');run(n,part);torch.cuda.empty_cache()




