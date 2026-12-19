"""Matched final-block fine-tunes. Training inputs cache only frozen blocks 1-11."""
from temporal_tail import tail,encoder,store,dest,cache,model,torch,np
from torch import nn
import torch.nn.functional as F
import time,copy,json,sys
modes=['normal','still','shuffle','sparse','reverse']
class MultiFrame(nn.Module):
 def __init__(self,e,kind):
  super().__init__()
  self.blocks=nn.ModuleList([copy.deepcopy(e.blocks[-1])])
  self.norms_block=nn.ModuleList([copy.deepcopy(e.norms_block[-1])])
  self.q=model(11)
  self.kind=kind
  self.velocity=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,1))
  self.order=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,1))
  self.delta=nn.Linear(256,128)
  self.match=nn.Linear(9,128)
  for layer in [self.delta,self.match]:
   nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
 def forward(self,x):
  b=x.size(0); q=self.q
  f=q.proj(q.norm(tail(self,x)))
  if self.kind in ['delta','match']:
   a=f[:,1:];prev=f[:,:-1]
   d=self.delta(torch.cat([a-prev,(a-prev).abs()],-1))
   if self.kind=='match':
    # Local 3x3 correspondence, no wrap-around across image edges.
    u=F.normalize(prev.float(),dim=-1).reshape(b,9,24,14,128)
    u=F.pad(u,(0,0,1,1,1,1))
    v=F.normalize(a.float(),dim=-1).reshape(b,9,24,14,128)
    sim=torch.stack([(v*u[:,:,i:i+24,j:j+14]).sum(-1) for i in range(3) for j in range(3)],-1)
    d=d+self.match((sim*8).softmax(-1).reshape(b,9,336,9))
   f=f+F.pad(d,(0,0,0,0,1,0))
  f=f.flatten(0,1)+q.space
  z=q.read(q.q.expand(b*10,-1,-1),f,f,need_weights=False)[0]
  z=z.reshape(b,10,4,128).transpose(1,2).flatten(0,1)+q.pos
  for layer in q.blocks:z=layer(z)
  p=q.head(torch.cat([z.mean(1),z.std(1,unbiased=False)],1)).reshape(b,4,4).diagonal(dim1=1,dim2=2).float().sigmoid()
  changes=z.reshape(b,4,10,128).diff(dim=2)
  return p,self.velocity(changes).squeeze(-1).float(),self.order(changes.abs().mean((1,2))).flatten().float()
def load(ids,testing=False):
 xs=[];ys=[];vs=[]
 for i in ids:
  path=store/f'last{i}.npz'
  for _ in range(900):
   if path.exists():break
   time.sleep(1)
  with np.load(path) as a:xs.append(np.stack([a[k] for k in modes[:5 if testing else 4]]))
  with np.load(cache/f'{i}.npz') as a:f=a['f'];y=a['w'].copy()
  span=np.ptp(f[:,:,0],axis=1)
  y[:,0]=np.clip(span/80,0,1)*np.clip((span-12)/12,0,1)
  y[:,1]=np.clip((y[:,1]-.14)/.86,0,1)
  still=np.stack([np.zeros(12),np.clip((f[:,10,1]-.14)/.86,0,1),np.zeros(12),f[:,10,3]],1)
  ys.append(np.stack([y,still,y,y,y]))
  frames=f[:,:,[0,1,3]]/[40,1,1]
  sparse=frames[:,np.round(np.linspace(0,19,10)).astype(int)]
  avg=frames.reshape(12,10,2,3).mean(2)
  vs.append(np.stack([avg,avg*0,avg*0,sparse,avg[:,::-1]]))
 return torch.from_numpy(np.concatenate(xs,1)),torch.tensor(np.concatenate(ys,1),dtype=torch.float32,device='cuda'),torch.tensor(np.concatenate(vs,1),dtype=torch.float32,device='cuda').diff(dim=2).transpose(2,3)
@torch.no_grad()
def predict(m,x):
 m.eval()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  return torch.stack([torch.cat([m(b.cuda())[0] for b in a.split(6)]) for a in x])
def train(e,kind,ds,steps):
 torch.manual_seed(2026)
 m=MultiFrame(e,kind).cuda()
 opt=torch.optim.AdamW([dict(params=m.blocks.parameters(),lr=3e-6),dict(params=[p for n,p in m.named_parameters() if not n.startswith('blocks.')],lr=7e-5)],weight_decay=.02,fused=True)
 x,y,v=ds
 rng=torch.Generator().manual_seed(971)
 for i in range(steps):
  ids=torch.randint(x.shape[1]//2,(2,),generator=rng)
  ids=(ids[:,None]*2+torch.arange(2)).flatten().repeat(2)
  aug=[3,1,3,2][i%4]
  ix=torch.tensor([0]*4+[aug]*4)
  m.train();opt.zero_grad(set_to_none=True)
  torch.manual_seed(740+i)
  with torch.autocast('cuda',dtype=torch.bfloat16):p,s,o=m(x[ix,ids].cuda())
  t=y[ix,ids]
  n=4 if aug==2 else 8
  err=p[:n]-t[:n]
  loss=err.square().mean()+.5*(err[1::2]-err[::2]).square().mean()
  if kind!='base':
   speed=(s[:n,[0,1,3]]-v[ix,ids][:n]).square().mean()
   order=F.binary_cross_entropy_with_logits(o,(ix.cuda()==2).float(),pos_weight=o.new_tensor(7.))
   aux=.07*speed+.015*order
   if aug==3:aux=aux+.3*(p[:4]-p[4:]).square().mean()
   if aug==2:aux=aux+.25*F.relu(p[4:,0]-t[:4,0]).square().mean()
   if i==0:
    grad=torch.autograd.grad(aux,[m.blocks[-1].attn.qkv.weight,m.q.proj.weight],retain_graph=True)
    print(kind,'aux gradient norms',*[float(g.norm()) for g in grad],flush=True)
   loss=loss+aux
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if i%30==29:print(kind,i+1,float(loss.detach()),flush=True)
 return m.eval()
def report(k,p,y):
 pp=p.reshape(5,-1,12,4)
 stats={}
 for j,name in enumerate(modes):
  a=pp[j]
  stats[name]=dict(positive=float(a[:,1:6:2,0].mean()),negative=float(a[:,:6:2,0].mean()),hold=float(a[:,7,1].mean()),mae=abs(p[j]-y[j]).mean(0).tolist() if j!=2 else None)
 print(k,[(key,round(row['positive'],3),round(row['negative'],3)) for key,row in stats.items()],flush=True)
 return stats
if __name__=='__main__':
 torch.set_num_threads(4)
 steps=120
 ds=load(range(24))
 test,y,_=load(range(48,56),True)
 e=encoder().requires_grad_(True)
 results={}
 for k in ['original','base','loss','delta','match']:
  m=MultiFrame(e,k).cuda() if k=='original' else train(e,k,ds,steps)
  p=predict(m,test)
  results[k]=report(k,p,y)
  np.savez(dest/f'{k}.npz',p=p.cpu().numpy(),y=y.cpu().numpy())
  if k!='original':torch.save(m.state_dict(),dest/f'{k}.pt')
  (dest/'results.json').write_text(json.dumps(results,indent=2))
  del m
