from features import *
from joint_train import head,objective,quality,targets,teacher,truth,load,score,D,per_clip,keys
import copy,csv,math
class Adapter(nn.Module):
 def __init__(self,width=768):
  super().__init__()
  self.proj=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,96),nn.LayerNorm(96))
  self.spatial=nn.Sequential(nn.Conv2d(192,96,3,2,1),nn.BatchNorm2d(96),nn.GELU(),nn.Conv2d(96,48,3,1,1),nn.BatchNorm2d(48),nn.GELU())
  self.project=nn.Sequential(nn.Linear(48*6*4,256),nn.LayerNorm(256),nn.GELU())
  self.temporal=nn.Sequential(nn.Conv1d(256,256,5,padding=2),nn.GroupNorm(16,256),nn.GELU(),nn.Conv1d(256,256,3,padding=1))
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(256,8,768,.05,'gelu',batch_first=True,norm_first=True) for i in range(4)])
  self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32))
 def forward(self,x):
  b=x.size(0)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=self.proj(x.bfloat16())
   delta=v.diff(dim=1,prepend=v[:,:1])
   features=torch.cat([v,delta],-1).view(-1,12,7,192).permute(0,3,1,2)
   h=self.project(self.spatial(features).reshape(b,60,-1))
   z=h+self.temporal(h.transpose(1,2)).transpose(1,2)
   out=self.head(self.blocks(z))
  return F.normalize(out.float(),dim=-1)
def teacher_tokens(cs):
 t=teacher()
 with torch.no_grad():
  j=targets([dict(c,start=c['start']+68) for c in cs]).cuda()
  return torch.cat([t(a) for a in j.split(32)])
@torch.no_grad()
def infer(v,x):
 v.eval()
 return torch.cat([v(b.cuda()) for b in x.split(4)])
def data(tag):
 x=np.load(P/(tag+'.npy'),mmap_mode='c')
 assert x.shape==(len(plan()[tag]),60,84,768)
 return torch.from_numpy(x)
def train():
 cs=plan()
 torch.manual_seed(366)
 allc=cs['train']+cs['dev']
 y=torch.from_numpy(np.stack([truth(c) for c in cs['train']])).cuda()
 q=teacher_tokens(allc)
 teach=q[:len(y)];ref=q[len(y):]
 x=data('train').clone();val=data('dev').cuda();dev=load('dev')
 assert (y[:791]-torch.from_numpy(np.load(W/'axes32/rgb.npz')['y'][~np.load(W/'axes32/rgb.npz')['dev']]).cuda()).abs().max()<1e-4
 v=Adapter().cuda().to(memory_format=torch.channels_last)
 print('adapter',sum(p.numel() for p in v.parameters()),flush=True)
 for phase,steps,batch_size in [('warm',2000,8),('joint',1800,4)]:
  v=fit(v,x,y,teach,val,ref,dev,phase,steps,batch_size)
  torch.cuda.empty_cache()
def fit(v,x,y,teach,val,ref,dev,phase,steps,b):
 joint=phase=='joint'
 m=head('joint/mix')
 m.train(joint);m.requires_grad_(joint)
 v.train()
 ema=copy.deepcopy(v).requires_grad_(False).eval();avg=copy.deepcopy(m).requires_grad_(False).eval()
 def values(a,b):return [p for model in ([a,b] if joint else [a]) for p in model.state_dict().values() if p.is_floating_point()]
 live=values(v,m);shadow=values(ema,avg)
 params=[p for p in list(m.parameters())+list(v.parameters()) if p.requires_grad]
 groups=[list(v.parameters())]+([list(m.parameters())] if joint else [])
 opt=torch.optim.AdamW([dict(params=g,lr=torch.tensor(.00001,device='cuda')) for g in groups],capturable=True,fused=True,weight_decay=.025)
 buf=torch.empty_like(x[:b],device='cuda')
 idx=torch.empty(b,device='cuda',dtype=torch.long)
 stats=torch.zeros(3,device='cuda')
 labels=torch.arange(60*b,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  target=teach[idx]
  z=v(buf)
  sim=z.flatten(0,1)@target.flatten(0,1).T
  cos=sim.diagonal().mean()
  loss=1-cos+(.08 if joint else .12)*F.cross_entropy(sim/.08,labels)
  if joint:
   a=y[idx]
   p,r=m(z)
   geom=objective(p,r,a[:,:,:3],a[:,:,3:].unflatten(-1,(3,3)))
   loss=loss+.65*geom
  else:geom=cos*0
  loss.backward();torch.nn.utils.clip_grad_norm_(params,1. if joint else 2.);opt.step()
  stats.add_(torch.stack([loss.detach(),cos.detach(),geom.detach()]))
 def evaluate(s):
  pred=infer(ema,val)
  d=score(avg,(pred.flatten(0,1),*dev[1:]))
  avg.eval()
  d['cosine']=(pred*ref).sum(-1).mean().item()
  return d,quality(d) if joint else -d['cosine']
 def save(s,d):
  torch.save(dict(step=s,dev=d,adapter=ema.state_dict(),decoder=avg.state_dict()),J/(phase+'.pt'))
 d,best=evaluate(0);save(0,d);print(phase,'init',d,flush=True)
 rng=np.random.default_rng(366)
 order=np.concatenate([rng.permutation(len(x)) for _ in range(steps*b//len(x)+1)])[:steps*b].reshape(steps,b)
 slots=[torch.empty_like(buf,device='cpu',pin_memory=True) for _ in range(3)]
 events=[torch.cuda.Event() for s in slots]
 log=[];start=time.time()
 for i,ix in enumerate(order):
  k=i%3;events[k].synchronize()
  torch.index_select(x,0,torch.from_numpy(ix),out=slots[k])
  buf.copy_(slots[k],non_blocking=True);events[k].record();idx.copy_(torch.from_numpy(ix))
  f=min((i+1)/100,1)*(.12+.88*math.cos(math.pi*i/steps/2)**2)
  for group,lr in zip(opt.param_groups,[.00011,.000024] if joint else [.00038]):group['lr'].fill_(lr*f)
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  s=i+1
  if s%10==0:
   with torch.no_grad():torch._foreach_lerp_(shadow,live,max(10/s,.11))
  if s%100==0:
   d,metric=evaluate(s);row=dict(step=s,seconds=time.time()-start,train=(stats/100).tolist(),dev=d)
   assert stats.isfinite().all() and np.isfinite(metric)
   stats.zero_();log.append(row);print(phase,row,flush=True)
   if metric<best:best=metric;save(s,d)
   (J/(phase+'.json')).write_text(json.dumps(log,indent=2))
 ck=torch.load(J/(phase+'.pt'),weights_only=True,map_location='cpu')
 v.load_state_dict(ck['adapter']);print('selected',phase,ck['step'],flush=True)
 return v
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):train()


