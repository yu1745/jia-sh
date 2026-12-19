"""Shared temporal transformer, aligned output grid of 60 predictions per clip."""
from context_data import torch,np,dest,store,model
from torch import nn
import torch.nn.functional as F
import time,copy,json,sys
class Head(nn.Module):
 def __init__(self):
  super().__init__()
  q=model(11)
  self.blocks=q.blocks
  self.pos=q.pos
  self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,4))
 def forward(self,x,local=False):
  # x B,T,A,D. No temporal pooling before attention.
  b,t=x.shape[:2]
  f=x.transpose(1,2).reshape(-1,10 if local else t,128)
  pos=F.interpolate(self.pos.transpose(1,2),size=f.shape[1],mode='linear',align_corners=False).transpose(1,2)
  f=f+pos
  for block in self.blocks:f=block(f)
  p=self.head(f).reshape(b,4,t,4).diagonal(dim1=1,dim2=3).sigmoid()
  return F.interpolate(p.transpose(1,2),size=60,mode='linear',align_corners=False).transpose(1,2)
def load(keys):
 rows=[]
 for i in [*range(48,72),*range(48)]:
  path=store/f'{i}.npz'
  for _ in range(600):
   if path.exists():break
   time.sleep(1)
  with np.load(path) as a:rows.append({k:a[k] for k in ['y','period',*keys]})
 return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
def train(k,x,y,seed):
 torch.manual_seed(seed)
 m=Head().cuda()
 opt=torch.optim.AdamW([dict(params=m.blocks.parameters(),lr=.00022),dict(params=[m.pos,*m.head.parameters()],lr=.001)],weight_decay=.02,fused=True)
 gen=torch.Generator().manual_seed(seed+7)
 best=1e6
 for step in range(1,241):
  ids=torch.randint(24,len(y),(8,),generator=gen)
  m.train();opt.zero_grad(set_to_none=True)
  p=m(x[ids],k=='short')
  loss=(p-y[ids]).square().mean()+.25*(p.diff(dim=1)-y[ids].diff(dim=1)).square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%30==0:
   m.eval()
   with torch.no_grad():val=float(abs(m(x[:8],k=='short')-y[:8]).mean())
   if val<best:best=val;state=copy.deepcopy(m.state_dict());epoch=step
 torch.save(state,dest/f'{k}_{seed}.pt')
 m.load_state_dict(state);m.eval()
 with torch.no_grad():p=m(x[8:24],k=='short').cpu().numpy()
 print(k,seed,epoch,round(best,4),flush=True)
 return p
def run():
 torch.set_num_threads(4)
 keys=['short','local','global2']
 data=load(keys)
 if '--dense' in sys.argv:
  keys=['dense']
  data['dense']=data['short']
 if '--four' in sys.argv:
  keys=['global4']
  data['global4']=np.stack([np.load(store/f'four{i}.npz')['z'] for i in [*range(48,72),*range(48)]])
 y=torch.tensor(data['y'].reshape(-1,60,4,4).mean(2),device='cuda',dtype=torch.float32)
 target=y[8:24].cpu().numpy();period=data['period'][8:24]
 for k in keys:
  x=torch.tensor(data[k],device='cuda')
  ps=np.stack([train(k,x,y,s) for s in [11,23,37]])
  p=ps.mean(0)
  np.savez(dest/f'{k}.npz',p=ps,y=target,period=period)
  print(k,'MAE',abs(p-target).mean((0,1)),flush=True)
if __name__=='__main__':run()
