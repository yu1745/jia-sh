from cache_stride import *
from decoder import ortho,angle,normed
from joint_train import quality
import copy,csv,math
STRIDES=(1,3,6)
N=1764
def arrays(idx,k,detail=False):
 # 0 is the projection of the pooled feature. 1:5 are projected quadrants. 5 is the signed time difference.
 x=np.empty((len(idx),60,12,7,6 if detail else 1,96),np.float16)
 for i,j in enumerate(idx):
  a=np.load(C/f'{j}.npy',mmap_mode='r')
  x[i]=a[STRIDES.index(k),:,:,:,:x.shape[-2]]
 return torch.from_numpy(x)
class ZBranch(nn.Module):
 def __init__(self):
  super().__init__()
  self.regions=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Linear(32,12))
  self.path=nn.Sequential(nn.Linear(12*84,128),nn.LayerNorm(128),nn.GELU())
  self.mix=nn.Sequential(nn.Linear(384,128),nn.LayerNorm(128))
  self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(128,4,384,.06,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.time=nn.Parameter(torch.randn(1,60,128)*.02)
  self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,4))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,v):
  f=self.path(self.regions(v).flatten(2))
  z=self.mix(torch.cat([f,f-f[:,:1],f.diff(dim=1,prepend=f[:,:1])],-1))
  p=self.head(self.layers(z+self.time)).float().flatten(1)*.15
  return p-p[:,:1]
class Readout(nn.Module):
 def __init__(self,mode):
  super().__init__()
  self.mode=mode
  a=Adapter()
  self.decoder=Decoder(288,6)
  ck=torch.load(R/'best.pt',map_location='cpu',weights_only=True)
  a.load_state_dict(ck['adapter']);self.decoder.load_state_dict(ck['decoder'])
  a.proj=nn.Identity();self.a=a
  self.detail=mode in ('space','space_time','space_z','time_z')
  self.temporal=mode in ('space_time','time_z')
  if self.detail:
   self.merge=nn.Linear(96*(5 if self.temporal else 4),96,bias=False)
   nn.init.zeros_(self.merge.weight)
  if mode.endswith('_z'):self.depth=ZBranch()
 def forward(self,x):
  b=x.size(0)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   x=x.bfloat16();v=x[...,0,:]
   if self.detail:
    extra=x[...,1:5,:]-v.unsqueeze(-2)
    if self.temporal:extra=torch.cat([extra,x[...,5:6,:]],-2)
    v=v+self.merge(extra.flatten(-2))
   z=self.a(v.reshape(b,60,84,96))
   if hasattr(self,'depth'):correction=self.depth(v)
  p,r=self.decoder(z)
  if hasattr(self,'depth'):p=torch.cat([p[:,:,:2],p[:,:,2:]+correction.unsqueeze(2)],2)
  return z,p,r
cols=keys+['depth_norm','cosine']
def metrics(pred,p,r,teacher):
 z,q,a=pred
 err=angle(ortho(a),r);norm=(normed(p)-normed(q)).abs()
 return torch.column_stack([err.mean(1),(err>90).float().mean(1)*100,(q-p).abs().mean(1)*1000,norm.mean((1,2)),norm[:,:,2].mean(1),(z*teacher).sum(-1).mean(1)])
@torch.no_grad()
def check(m,x,y,t):
 m.eval()
 out=[]
 for a,b,c in zip(x.split(4),y.split(4),t.split(4)):
  out.append(metrics(m(a.cuda()),b[:,:,:3],b[:,:,3:].unflatten(-1,(3,3)),c))
 return torch.cat(out).cpu().numpy()
def key(k,mode):return f'k{k}_{mode}'
def fit(k,mode,x,y,t,val,steps=1000):
 torch.manual_seed(366)
 m=Readout(mode).cuda().to(memory_format=torch.channels_last)
 ema=copy.deepcopy(m).requires_grad_(False).eval()
 live=[p for p in m.state_dict().values() if p.is_floating_point()]
 avg=[p for p in ema.state_dict().values() if p.is_floating_point()]
 groups=[list(m.a.parameters()),list(m.decoder.parameters())]
 rates=[.000085,.000021]
 if m.detail:groups.append(list(m.merge.parameters()));rates.append(.00045)
 if hasattr(m,'depth'):groups.append(list(m.depth.parameters()));rates.append(.00035)
 opt=torch.optim.AdamW([dict(params=g,lr=torch.tensor(.00001,device='cuda')) for g in groups],capturable=True,fused=True,weight_decay=.025)
 b=4;buf=torch.empty_like(x[:b],device='cuda');ids=torch.empty(b,device='cuda',dtype=torch.long)
 labels=torch.arange(b*60,device='cuda')
 stat=torch.zeros(3,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  target=t[ids];a=y[ids];p=a[:,:,:3];r=a[:,:,3:].unflatten(-1,(3,3))
  z,q,h=m(buf)
  sim=z.flatten(0,1)@target.flatten(0,1).T
  cos=sim.diagonal().mean()
  geom=objective(q,h,p,r)
  loss=1-cos+.08*F.cross_entropy(sim/.08,labels)+.65*geom
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  stat.add_(torch.stack([loss.detach(),cos.detach(),geom.detach()]))
 tag=key(k,mode)
 best=1e9;log=[];start=time.time()
 def evaluate(s):
  nonlocal best
  d=dict(zip(cols,check(ema,*val).mean(0).tolist()))
  assert np.isfinite(quality(d))
  row=dict(step=s,dev=d,seconds=time.time()-start)
  if s:row['train']=(stat/100).tolist();stat.zero_()
  if quality(d)<best:
   best=quality(d)
   torch.save(dict(k=k,mode=mode,state=ema.state_dict(),step=s,dev=d),A/(tag+'.pt'))
  log.append(row)
  (A/(tag+'.json')).write_text(json.dumps(log,indent=2))
  if s in [0,500,steps]:print(tag,s,round(d['rotation_deg'],2),round(d['depth_mm'],2),round(d['norm_mae'],4),round(time.time()-start,1),flush=True)
 evaluate(0)
 # Use identical examples, dropout schedule and optimization budget for every arm.
 torch.manual_seed(814)
 rng=np.random.default_rng(366);order=np.concatenate([rng.permutation(len(x)) for _ in range(steps*b//len(x)+1)])[:steps*b].reshape(steps,b)
 slots=[torch.empty_like(buf,device='cpu',pin_memory=True) for _ in range(3)]
 events=[torch.cuda.Event() for s in slots]
 m.train()
 for i,ix in enumerate(order):
  j=i%3;events[j].synchronize()
  torch.index_select(x,0,torch.from_numpy(ix),out=slots[j])
  buf.copy_(slots[j],non_blocking=True);events[j].record();ids.copy_(torch.from_numpy(ix))
  f=min((i+1)/70,1)*(.12+.88*math.cos(math.pi*i/steps/2)**2)
  for group,lr in zip(opt.param_groups,rates):group['lr'].fill_(lr*f)
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  s=i+1
  if s%10==0:
   with torch.no_grad():torch._foreach_lerp_(avg,live,max(10/s,.11))
  if s%100==0:evaluate(s)
 return best
def training():
 cs=plan()
 train=cs['train'];dev=cs['dev'];t=teacher_tokens(train+dev)
 y=torch.tensor(np.stack([truth(c) for c in train+dev]),device='cuda')
 results={}
 def arm(k,mode,x,v):
  score=fit(k,mode,x,y[:N],t[:N],(v,y[N:],t[N:]))
  results[key(k,mode)]=score
  torch.cuda.empty_cache()
 def read(k,d):
  return arrays(range(237,237+N),k,d),arrays(range(42),k,d).cuda()
 for k in STRIDES:
  arm(k,'mean',*read(k,False))
 k=min(STRIDES,key=lambda n:results[key(n,'mean')])
 print('selected stride',k,flush=True)
 x,v=read(k,True)
 for mode in ('space','space_time'):arm(k,mode,x,v)
 mode=min(['mean','space','space_time'],key=lambda name:results[key(k,name)])
 # Include the spatial+depth arm even if mean pooling wins.
 for candidate in dict.fromkeys(['mean_z',{'mean':'space_z','space':'space_z','space_time':'time_z'}[mode]]):
  arm(k,candidate,x if candidate!='mean_z' else x[...,0:1,:].contiguous(),v if candidate!='mean_z' else v[...,0:1,:].contiguous())
 best=min(results,key=results.get)
 print('selected',best,results,flush=True)
 (A/'selection.json').write_text(json.dumps(dict(stride=k,mode=mode,best=best,quality=results),indent=2))
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):training()
