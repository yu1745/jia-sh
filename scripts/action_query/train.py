"""A/C share one temporal stream; B/D have five independent streams with tied weights."""
from generate import cache,out,plan,names
import numpy as np,json,time,copy,torch
from torch import nn
class QueryNet(nn.Module):
 def __init__(self,independent,actions=5):
  super().__init__()
  self.independent=independent
  self.norm=nn.LayerNorm(768)
  self.proj=nn.Linear(768,128)
  self.space=nn.Parameter(torch.randn(336,128)*.05)
  self.q=nn.Parameter(torch.randn(actions,128)*.2)
  self.read=nn.MultiheadAttention(128,4,batch_first=True,dropout=0.)
  self.pos=nn.Parameter(torch.randn(1,10,128)*.05)
  self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(128,4,256,.1,'gelu',batch_first=True,norm_first=True) for _ in range(3)])
  self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,actions))
 def forward(self,x):
  b,t=x.shape[:2]
  f=self.proj(self.norm(x.flatten(0,1)))+self.space
  z=self.read(self.q.expand(b*t,-1,-1),f,f,need_weights=False)[0]
  z=z.reshape(b,t,len(self.q),128).transpose(1,2)
  if not self.independent:z=z.mean(1,keepdim=True)
  z=z.flatten(0,1)+self.pos
  for layer in self.blocks:z=layer(z)
  v=self.head(torch.cat([z.mean(1),z.std(1,unbiased=False)],1)).reshape(b,-1,len(self.q))
  return (v.diagonal(dim1=1,dim2=2) if self.independent else v[:,0]).float().sigmoid()
def labels():
 jobs=plan()
 assert jobs==json.loads((out/'plan.json').read_text())
 y=np.array([r['y'] for r in jobs],'f')
 assert np.all((y[1::2]!=y[::2]).sum(1)==1)
 assert ((y[:1080]>0).sum(1)<=2).all() and ((y[1081::2]>0).sum(1)==3).all()
 assert not set(r['body'] for r in jobs[:1080])&set(r['body'] for r in jobs[1320:])
 return y
def diff(y):return y[1::2]-y[::2]
@torch.inference_mode()
def evaluate(ms,x):
 for m in ms.values():m.eval()
 pred={k:[] for k in ms}
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for xx in x.split(16):
   v=xx.cuda()
   for k,m in ms.items():pred[k].append(m(v))
 return {k:torch.cat(v).cpu().numpy() for k,v in pred.items()}
def train(ds,y,seed,*,out=out,models='ABCD',ntrain=960,dev_start=960,dev_end=1080,combo=False,steps=400):
 ms={};opts={};hist={};best={};states={}
 for k in models:
  torch.manual_seed(seed)
  m=QueryNet(k in 'BD').cuda()
  ms[k]=m;opts[k]=torch.optim.AdamW(m.parameters(),lr=.00035,weight_decay=.02,fused=True)
  hist[k]=[];best[k]=1e6
 target=torch.tensor(y,device='cuda')
 order=torch.randint(ntrain//2,(steps,12),generator=torch.Generator().manual_seed(seed+7))
 ids=(2*order[:,:,None]+torch.arange(2)).reshape(steps,24)
 start=time.time()
 for step,idx in enumerate(ids,1):
  x=ds[idx].cuda();t=target[idx.cuda()]
  for k,m in ms.items():
   m.train();opts[k].zero_grad(set_to_none=True)
   torch.manual_seed(seed*1000+step)
   with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x)
   loss=(p-t).square().mean()
   if k in 'CD':loss=loss+.5*(diff(p)-diff(t)).square().mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opts[k].step()
  if step%50==0:
   dev=slice(dev_start+int(combo),dev_end,2 if combo else 1)
   ev=evaluate(ms,ds[dev])
   for k,v in ev.items():
    mae=float(abs(v-y[dev]).mean());assert np.isfinite(mae)
    hist[k].append([step,mae])
    if mae<best[k]:best[k]=mae;states[k]=copy.deepcopy(ms[k].state_dict())
   print(seed,step,[round(hist[k][-1][1],4) for k in ms],round(time.time()-start,1),flush=True)
 for k,m in ms.items():
  m.load_state_dict(states[k]);torch.save(states[k],out/f'{k}{seed}.pt')
 np.savez(out/f'pred{seed}.npz',**evaluate(ms,ds[dev_end:]))
 (out/f'history{seed}.json').write_text(json.dumps(hist))
if __name__=='__main__':
 torch.set_num_threads(5)
 y=labels()
 ds=torch.empty((len(y),10,336,768),dtype=torch.float16)
 for i in range(len(y)//12):
  ds[i*12:i*12+12].copy_(torch.from_numpy(np.load(cache/f'{i}.npy')))
 print(ds.shape,sum(p.numel() for p in QueryNet(True).parameters()),flush=True)
 for seed in [11,23,37]:
  if not (out/f'history{seed}.json').exists():train(ds,y,seed)
