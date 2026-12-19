from train import torch,np,diff,evaluate
from expand import g,plan,base,cache,train_end,dev_end,half
from four_score import load,folder
from four_data import block,store
import time,copy,json
torch.set_num_threads(5)
jobs=plan()
n=len(jobs)
ds=torch.empty((n+112*12,10,336,768),dtype=torch.float16)
ys=[r['y'][:4] for r in jobs]
for i in range(len(ds)//12):
 if i<n//12:
  path=(g.cache if i<base//12 else cache)/f'{i}.npy'
 else:
  j=i-n//12
  path=store/f'{j}.npy'
  ys.extend(block(j%56)[2])
 for _ in range(300):
  if path.exists() and path.stat().st_size>=61931520:break
  time.sleep(1)
 ds[12*i:12*i+12].copy_(torch.from_numpy(np.load(path)))
 if i%80==0:print('load',i,flush=True)
y=np.array(ys,'f')
target=torch.tensor(y,device='cuda')
# Two extra camera groups for development, eight held-out groups per framing for test.
dev=torch.cat([torch.arange(train_end+1,dev_end,2),torch.arange(n+46*12,n+48*12),torch.arange(n+102*12,n+104*12)])
test=torch.cat([torch.arange(n-half,n),torch.arange(n+48*12,n+56*12),torch.arange(n+104*12,len(ds))])
for seed in (11,23,37):
 torch.manual_seed(seed)
 m=load(seed,'old').cuda()
 before=evaluate({'m':m},ds[test])['m']
 opt=torch.optim.AdamW(m.parameters(),lr=.00012,weight_decay=.02,fused=True)
 best=1e6;history=[]
 for step in range(1,301):
  orig=torch.randint(train_end//2,(6,))
  extra=torch.randint(46*6,(3,))+n//2
  idx=(2*torch.cat([orig,extra,extra+56*6])[:,None]+torch.arange(2)).flatten()
  m.train();opt.zero_grad(set_to_none=True)
  x=ds[idx].cuda();t=target[idx.cuda()]
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x)
  loss=(p-t).square().mean()+.5*(diff(p)-diff(t)).square().mean()+.15*(p[12:18]-p[18:]).square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step()
  if step%50==0:
   v=evaluate({'m':m},ds[dev])['m']
   err=abs(v-y[dev.numpy()]).mean(1)
   metric=float(.5*err[:96].mean()+.5*err[96:].mean())
   if metric<best:best=metric;state=copy.deepcopy(m.state_dict())
   history.append([step,metric]);print(seed,step,round(metric,4),flush=True)
 m.load_state_dict(state)
 torch.save(state,folder/f'new{seed}.pt')
 after=evaluate({'m':m},ds[test])['m']
 np.savez(folder/f'test{seed}.npz',old=before,new=after,y=y[test.numpy()])
 (folder/f'dev{seed}.json').write_text(json.dumps(history))
for k in ['old','new']:
 p=np.mean([np.load(folder/f'test{s}.npz')[k] for s in (11,23,37)],0)
 print(k,'orig',abs(p[1:half:2]-y[test.numpy()][1:half:2]).mean(0))
 for j in [half,half+96]:
  a=p[j:j+96].reshape(8,12,4)
  print(j,'walk',a[:,0:6:2,0].mean(),'hip+',a[:,1:6:2,0].mean(),'hold',a[:,7,1].mean(),'squat-',a[:,6:12:2,1].mean())
