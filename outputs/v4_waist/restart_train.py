"""Single-action restart. Five controlled readouts, one shared data transfer."""
from restart_labels import *
import time,copy,torch
from torch import nn
import torch.nn.functional as F
import grid_probe as gp
from concurrent.futures import ThreadPoolExecutor
seeds=[11,23,37]
names=['plain','weighted','open','track','dual']
from restart_heads import Track,model
def inp(ds,order):
 # Two pinned batches, CPU gather and separate CUDA copy stream. Never recycle before DMA completion.
 st=torch.cuda.Stream()
 host=[torch.empty((8,*ds.shape[1:]),dtype=ds.dtype,pin_memory=True) for _ in range(2)]
 events=[None,None]
 def fill(n):
  b=n%2
  if events[b] is not None:events[b].synchronize()
  arr=host[b].numpy()
  list(pool.map(lambda j:np.copyto(arr[j],ds[order[n,j]].numpy()),range(8)))
 def upload(n):
  b=n%2
  with torch.cuda.stream(st):
   x=host[b].to('cuda',non_blocking=True)
   events[b]=st.record_event()
  return x
 with ThreadPoolExecutor(5) as pool,ThreadPoolExecutor(1) as loader:
  fill(0);x=upload(0)
  for n in range(len(order)):
   if n+1<len(order):task=loader.submit(fill,n+1)
   torch.cuda.current_stream().wait_event(events[n%2])
   x.record_stream(torch.cuda.current_stream())
   yield x
   if n+1<len(order):task.result();x=upload(n+1)
def err(pred,tgt,kind):
 a=pred[...,0] if pred.ndim==3 else pred
 y=tgt[...,0];w=1+3*(y/.5).clamp(0,1).square()
 loss=((a-y).square()*(1. if kind=='plain' else w)).mean()
 if kind=='dual':
  s=tgt[...,1];loss=loss+.55*((pred[...,1]-s).square()*(1+2*s.abs())).mean()
 return loss
def info(v,h):
 a=v[...,0] if v.ndim==3 else v
 q=gp.metrics(a,h[...,0]);g=h[...,0]>=.35
 q['precision']=float(g[a>=.35].mean()) if (a>=.35).any() else 0.
 q['fp']=float((a[~g]>=.35).mean())
 if v.ndim==3:
  q['signed_r']=float(gp.corr(v[...,1],h[...,1]))
  mask=abs(h[...,1])>=.35
  q['direction']=float((v[...,1][mask]*h[...,1][mask]>0).mean())
 return q
def criterion(q):
 # Predeclared dev-only score. Same formula for every candidate, no threshold search.
 return q['r']+.5*q['ap']-q['mae']-q['strong']
@torch.no_grad()
def infer(ms,a):
 pieces={k:[] for k in ms}
 for m in ms.values():m.eval()
 for v in a.split(8):
  x=v.cuda()
  for k,m in ms.items():
   z=m(x)
   if k=='track':z=z[...,0]
   pieces[k].append(z)
 return {k:torch.cat(z).cpu().numpy() for k,z in pieces.items()}
def train(ds,seed,steps=600,smoke=False):
 targets=np.load(D/'labels.npz')
 assert np.array_equal(targets['ix'],gp.ix)
 y=np.stack([targets['strength'],targets['phase']],-1)
 gt=torch.tensor(y,device='cuda')
 gen=torch.Generator().manual_seed(seed+122)
 order=torch.randint(193,len(ds),(steps,24),generator=gen).reshape(-1,8)
 ms={};opts={};best={};dev={};states={};hist={};at={}
 for name in names:
  dest=D/f'B_{name}';dest.mkdir(exist_ok=True)
  if not smoke and (dest/f'{seed}.json').exists():continue
  torch.manual_seed(seed)
  m=model(name).cuda()
  opts[name]=torch.optim.AdamW(m.parameters(),lr=.0005,fused=True)
  ms[name]=m;best[name]=-1e8;hist[name]=[]
 if not ms:return
 print('models',[(k,sum(p.numel() for p in m.parameters())) for k,m in ms.items()],flush=True)
 start=time.time()
 oi=order.cuda()
 for n,x in enumerate(inp(ds,order.numpy())):
  step=n//3+1
  if n<3 or smoke:assert torch.equal(x.cpu(),ds[order[n]]),n
  for k,m in ms.items():
   if n%3==0:opts[k].zero_grad(set_to_none=True)
   torch.manual_seed(seed*10000+n)
   out=m(x);loss=err(out,gt[oi[n]],k)/3;loss.backward()
   if n%3==2:opts[k].step()
  if n%3==2 and (step%50==0 or step==steps):
   v=infer(ms,ds[159:193])
   for k,m in ms.items():
    q=info(v[k],y[159:193]);sc=criterion(q);assert np.isfinite(sc)
    hist[k].append(dict(step=step,score=sc,**q))
    if sc>best[k]:
     best[k]=sc;dev[k]=v[k];states[k]=copy.deepcopy(m.state_dict());at[k]=step
    m.train()
   print(seed,step,[(k,round(vv[-1]['r'],3),round(vv[-1]['gain'],3)) for k,vv in hist.items()],round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
 if smoke:return
 for k,m in ms.items():m.load_state_dict(states[k])
 test=infer(ms,ds[:159])
 for k,m in ms.items():
  tag=D/f'B_{k}'/str(seed)
  torch.save(states[k],tag.with_suffix('.pt'))
  np.savez(tag.with_suffix('.npz'),dev=dev[k],test=test[k])
  tag.with_suffix('.json').write_text(json.dumps(dict(dev=hist[k],step=at[k],best=best[k],test=info(test[k],y[:159])),indent=2))
  print('done',seed,k,at[k],round(best[k],4),flush=True)
if __name__=='__main__':
 gp.raw=C/'B20'
 smoke='--smoke' in sys.argv
 ds=gp.prep(336,202 if smoke else len(ix))
 if smoke:train(ds,11,3,True)
 else:
  for seed in seeds:train(ds,seed)
