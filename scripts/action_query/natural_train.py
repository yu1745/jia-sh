from train import torch,np,diff,evaluate
from four_score import load
from natural import dest,cache,calibrate
from audit_scores import score,reference
from expand import g,plan,cache as old_cache,base,dev_end,train_end,half
import time,copy,json
torch.set_num_threads(5)
jobs=plan()
n=len(jobs)
ds=torch.empty((n+56*24,10,336,768),dtype=torch.float16)
ys=[]
def label(w,f):
 # Preserve normal-range twist, soften low-amplitude natural gait and shallow flexion.
 span=np.ptp(f[:,:,0],axis=1)
 w[:,0]=np.clip(span/80,0,1)*np.clip((span-12)/12,0,1)
 w[:,1]=np.clip((w[:,1]-.14)/.86,0,1)
 return w
refs={}
for i in range(n//12):
 rows=jobs[12*i:12*i+12]
 body=rows[0]['body']
 if body not in refs:refs[body]=calibrate(reference(body)[0])
 w,f=score(body,np.concatenate([g.motion(c) for c in rows]),calibration=refs[body])
 ys.append(label(w,f))
 path=(g.cache if i<base//12 else old_cache)/f'{i}.npy'
 ds[12*i:12*i+12].copy_(torch.from_numpy(np.load(path)))
for i in range(56):
 path=cache/f'{i}.npz'
 for _ in range(600):
  if path.exists():break
  time.sleep(1)
 with np.load(path) as a:
  ds[n+i*24:n+i*24+24].copy_(torch.from_numpy(a['z'].reshape(24,10,336,768)))
  ys.extend([label(a['w'],a['f'])]*2)
 if i%10==0:print('load',i,flush=True)
y=np.concatenate(ys).astype('f')
assert np.isfinite(y).all() and len(y)==len(ds)
np.save(dest/'targets.npy',y)
target=torch.tensor(y,device='cuda')
dev=torch.cat([torch.arange(train_end+1,dev_end,2),torch.arange(n+44*24,n+48*24)])
test=torch.cat([torch.arange(n-half,n),torch.arange(n+48*24,len(ds))])
for seed in (11,23,37):
 torch.manual_seed(seed)
 before=evaluate({'m':load(seed,'new').cuda()},ds[test])['m']
 m=load(seed,'old').cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.00012,weight_decay=.02,fused=True)
 best=1e6;history=[]
 for step in range(1,301):
  orig=torch.randint(train_end//2,(6,))
  extra=torch.randint(44,(3,))*12+torch.randint(6,(3,))+n//2
  idx=(2*torch.cat([orig,extra,extra+6])[:,None]+torch.arange(2)).flatten()
  m.train();opt.zero_grad(set_to_none=True)
  x=ds[idx].cuda();t=target[idx.cuda()]
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x)
  loss=(p-t).square().mean()+.5*(diff(p)-diff(t)).square().mean()+.15*(p[12:18]-p[18:]).square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step()
  if step%50==0:
   v=evaluate({'m':m},ds[dev])['m']
   metric=float(abs(v-y[dev.numpy()]).mean())
   if metric<best:best=metric;state=copy.deepcopy(m.state_dict())
   history.append([step,metric]);print(seed,step,round(metric,4),flush=True)
 m.load_state_dict(state)
 torch.save(state,dest/f'new{seed}.pt')
 after=evaluate({'m':m},ds[test])['m']
 np.savez(dest/f'test{seed}.npz',old=before,new=after,y=y[test.numpy()])
 (dest/f'dev{seed}.json').write_text(json.dumps(history))
for k in ['old','new']:
 p=np.mean([np.load(dest/f'test{s}.npz')[k] for s in (11,23,37)],0)
 err=abs(p-y[test.numpy()])
 a=p[half:].reshape(8,2,12,4)
 print(k,'orig',err[1:half:2].mean(0),'natural',err[half:].mean(0),'view',abs(a[:,0]-a[:,1]).mean((0,1)))
 print('step',a[:,:,2:6:2,0].mean(),'hold',a[:,:,7,1].mean(),'squat-',a[:,:,6:12:2,1].mean())
