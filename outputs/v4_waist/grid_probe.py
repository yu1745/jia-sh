"""Single target, same windows, frozen encoder, isolated spatial ablations."""
from vit_read import *
import sys,time,copy
from torch import nn
root=p.parents[1]
original='--original' in sys.argv
raw=root/'cache/v4_waist'/('grid336_original' if original else 'grid336')
dest=out/('space_original' if original else 'space')
dest.mkdir(exist_ok=True)
d=np.load(root/'work/semantic_v4/labels.npz')
q=np.loadtxt(p/'quarantine.csv',delimiter=',')
ok=(q[:,2]==0)&(q[:,3]<10)
ix=np.r_[np.flatnonzero(ok[1238:])+1238,np.flatnonzero(ok[1196:1238])+1196,np.flatnonzero(ok[:1196])]
ids=d['ids'][ix]; y=abs(d['labels'][ix,:,13]).astype('f')
assert len(ix)==1263 and not set(ids[:159])&set(ids[159:]) and not set(ids[159:193])&set(ids[193:])
assert np.allclose(y[:159],np.load(out/'strength_gt.npy'))
from restart_heads import Grid,view,modes
def prep(k,limit):
 t=time.time()
 a=torch.empty((limit,60,k,768),dtype=torch.float16)
 for n,i in enumerate(ix[:limit]):
  path=raw/f'{i}.npy'
  while not path.exists():time.sleep(2)
  z=torch.from_numpy(np.load(path))
  a[n].copy_(view(z,k))
  if n%250==249:print('load',k,n+1,round(time.time()-t,2),flush=True)
 return a
def metrics(v,h):
 g=h>=.35
 return dict(r=float(corr(v,h)),gain=float(v[g].mean()/h[g].mean()),ap=float(average_precision_score(g.ravel(),v.ravel())),mae=float(abs(h-v).mean()),strong=float(abs(h-v)[g].mean()),recall=float((v[g]>=.35).mean()),shift=float(corr(np.roll(v,120,1),h)))
def train(a,k,seed,steps=600,smoke=False):
 torch.manual_seed(seed)
 m=Grid(k).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0005,fused=True)
 target=torch.tensor(y,device='cuda')
 best=-1.;hist=[];t=time.time()
 gen=torch.Generator().manual_seed(seed+122)
 order=torch.randint(193,len(a),(steps,24),generator=gen)
 buf=torch.empty((8,*a.shape[1:]),dtype=a.dtype,pin_memory=True)
 def batch(i):
  torch.index_select(a,0,i,out=buf[:len(i)])
  return buf[:len(i)].cuda()
 @torch.no_grad()
 def pred(first,last):
  m.eval()
  return torch.cat([m(batch(j)) for j in torch.arange(first,last).split(8)]).cpu().numpy()
 samples=[]
 for step,idx in enumerate(order):
  measure=dest.name=='6' and seed==11 and 30<=step<45
  if measure:
   torch.cuda.synchronize()
   ts=time.perf_counter();tt=np.zeros(4)
  opt.zero_grad(set_to_none=True)
  for i in idx.split(8):
   if measure:
    t1=time.perf_counter()
    torch.index_select(a,0,i,out=buf[:len(i)])
    t2=time.perf_counter()
    xb=buf[:len(i)].cuda()
    torch.cuda.synchronize();t3=time.perf_counter()
   else:xb=batch(i)
   v=m(xb);loss=(v-target[i]).square().mean()/3
   loss.backward()
   if measure:
    torch.cuda.synchronize()
    tt[:3]+=[t2-t1,t3-t2,time.perf_counter()-t3]
  opt.step()
  if measure:
   torch.cuda.synchronize()
   tt[3]=time.perf_counter()-ts
   samples.append(tt*1000)
   if step==44:
    np.savetxt(dest/'timings.csv',samples,delimiter=',',header='host_gather_ms,transfer_ms,forward_backward_ms,total_serial_ms')
    print('timing',np.mean(samples,axis=0),flush=True)
  if step%50==49 or step+1==steps:
   s=corr(pred(159,193),y[159:193]);m.train()
   hist.append([step+1,float(s)])
   if s>best:best=s;state=copy.deepcopy(m.state_dict());at=step+1
   print(k,seed,step+1,round(s,4),round(time.time()-t,1),round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
 m.load_state_dict(state)
 if smoke:return
 v=pred(0,159);r=metrics(v,y[:159])
 print('test',k,seed,at,r,flush=True)
 tag=dest/f'{k}_{seed}'
 np.save(tag.with_suffix('.npy'),v)
 torch.save(state,tag.with_suffix('.pt'))
 tag.with_suffix('.json').write_text(json.dumps(dict(metrics=r,at=at,dev=hist,params=sum(v.numel() for v in m.parameters())),indent=2))
if __name__=='__main__':
 if 'smoke' in sys.argv:
  for k in [4,336]:
   a=prep(k,200);train(a,k,11,4,True);del a
 else:
  for k in list(map(int,[a for a in sys.argv[1:] if a!='--original'])) or ([336] if original else [4,16,84,64,336]):
   a=prep(k,len(ix))
   for seed in [11,23,37]:
    if not (dest/f'{k}_{seed}.json').exists():train(a,k,seed)
   del a
