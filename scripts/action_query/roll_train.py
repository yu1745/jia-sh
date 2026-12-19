"""Four vs five queries from the exact same four-action checkpoint."""
from action_cache_paths import action_cache
from knee_features import torch,np,d,src,seeds,batches,QueryNet
from train import diff
from pathlib import Path
import time,copy
dest=src.parent/'roll'
class RollNet(QueryNet):
 def __init__(self):
  super().__init__(True,4)
  self.roll_query=torch.nn.Parameter(torch.randn(1,128)*.2)
  self.roll_head=torch.nn.Linear(256,1)
  torch.nn.init.zeros_(self.roll_head.bias)
 def forward(self,x):
  b,t=x.shape[:2]
  f=self.proj(self.norm(x.flatten(0,1)))+self.space
  def stream(q):
   z=self.read(q.expand(b*t,-1,-1),f,f,need_weights=False)[0]
   z=z.reshape(b,t,len(q),128).transpose(1,2).flatten(0,1)+self.pos
   for layer in self.blocks:z=layer(z)
   return z
  z=stream(self.q)
  first=self.head(torch.cat([z.mean(1),z.std(1,unbiased=False)],1)).reshape(b,4,4).diagonal(dim1=1,dim2=2)
  z=stream(self.roll_query)
  # Center frames represent signed pose, not motion magnitude.
  last=self.roll_head(self.head[0](torch.cat([z[:,4:6].mean(1),z.mean(1)],1)))
  return torch.cat([first,last],1).float().sigmoid()
def prepare():
 y=np.load(src/'targets.npy');y[:,1]=np.load(d/'targets.npy')[2]
 y=np.column_stack([y,np.full(len(y),.5)]).astype('f')
 import tempfile
 with tempfile.NamedTemporaryFile(dir=action_cache('roll'),delete=False) as tmp:
  name=tmp.name
 ds=torch.from_numpy(np.memmap(name,mode='w+',dtype='f2',shape=(len(y)+768,10,336,768)))
 import atexit
 atexit.register(lambda:Path(name).unlink(missing_ok=True))
 for i,a in enumerate(batches('synthetic')):
  ds[12*i:12*i+12].copy_(torch.from_numpy(a))
 assert 12*(i+1)==len(y)==5184
 labels=[y]
 for i in range(64):
  path=action_cache('roll')/f'{i}.npz'
  for _ in range(300):
   if path.exists():break
   time.sleep(1)
  with np.load(path) as a:
   labels.append(a['y'])
   ds[5184+i*12:5196+i*12].copy_(torch.from_numpy(a['z']))
 return ds,torch.from_numpy(np.concatenate(labels)).cuda()
@torch.no_grad()
def predict(ms,ds,ids):
 result={k:[] for k in ms}
 for m in ms.values():m.eval()
 for ix in ids.split(16):
  x=ds[ix].cuda()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for k,m in ms.items():result[k].append(m(x).cpu())
 return {k:torch.cat(v).numpy() for k,v in result.items()}
def run():
 torch.set_num_threads(5)
 ds,y=prepare()
 test=torch.cat([torch.arange(3456,3840),torch.arange(4992,5184),torch.arange(5760,5952)])
 for seed in seeds:
  torch.manual_seed(seed)
  A=QueryNet(True,4)
  A.load_state_dict(torch.load(src.parent/'knee'/f'step{seed}.pt',map_location='cpu',weights_only=True))
  B=RollNet()
  missing=B.load_state_dict(A.state_dict(),strict=False)
  assert len(missing.missing_keys)==3 and not missing.unexpected_keys
  ms={'A':A.cuda(),'B':B.cuda()}
  opts={k:torch.optim.AdamW(m.parameters(),lr=.000085,weight_decay=.02,fused=True) for k,m in ms.items()}
  rng=torch.Generator().manual_seed(seed+7)
  for step in range(1,201):
   idx=torch.cat([torch.randint(1440,(3,),generator=rng),1920+torch.randint(528,(2,),generator=rng),2592+torch.randint(288,(5,),generator=rng)])
   idx=(2*idx[:,None]+torch.arange(2)).flatten()
   x=ds[idx].cuda();t=y[idx.cuda()]
   for k,m in ms.items():
    torch.manual_seed(seed*1000+step)
    opt=opts[k];opt.zero_grad(set_to_none=True);m.train()
    with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x)
    if step==1:
     if k=='A':base=p.detach()
     else:assert torch.equal(base,p[:,:4])
    err=p-t[:,:p.shape[1]]
    loss=err.square().sum(1).mean()/4+.5*diff(err).square().sum(1).mean()/4
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
   if step%50==0:print(seed,step,round(float(loss.detach()),4),flush=True)
  for k,m in ms.items():torch.save(m.state_dict(),dest/f'{k}{seed}.pt')
  np.savez(dest/f'test{seed}.npz',y=y[test.cuda()].cpu().numpy(),**predict(ms,ds,test))
  print('evaluated',seed,flush=True)
if __name__=='__main__':run()
