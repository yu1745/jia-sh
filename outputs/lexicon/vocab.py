from data import *
import torch,math,time
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
torch.set_float32_matmul_precision('high')
def inputs(x):
 j=x[...,:51].unflatten(-1,(17,3))
 center=j[:,:,[5,6,11,12]].mean(2)
 return torch.cat([(j-center.unsqueeze(2)).flatten(2),torch.diff(center,dim=1,prepend=center[:,:1])*6],2)
# scaled torso velocity = m/s * 0.2
def groups(part):
 if not part:return [list(range(54))]
 return [[3*i+k for i in ids for k in range(3)] for ids in [[0,1,2,3,4,5,6,11,12],[7,9],[8,10],[13,15],[14,16],[17]]]
def nearest(x,c):
 return torch.cat([(2*chunk@c.T-c.square().sum(1)).argmax(1) for chunk in x.split(8192)])
def fitvq(x,k):
 c=x[torch.randperm(len(x),device='cuda')[:k]].clone()
 for _ in range(22):
  i=nearest(x,c)
  count=x.new_zeros(k).index_add_(0,i,x.new_ones(len(i)))
  sums=torch.zeros_like(c).index_add_(0,i,x)
  c=torch.where(count[:,None]>0,sums/count[:,None].clamp_min(1),c)
 return c
def learn(x,steps,kind,sz):
 # Fit PCA and codebooks using only the training subset.
 n=len(x)*120//steps
 rows=torch.randint(n,(98304,),device='cuda')
 sample=x.view(-1,steps,54)[rows]
 code=[]
 for g,idx in enumerate(groups(kind=='parts')):
  a=sample[:,:,idx].flatten(1)
  mu=a.mean(0);a=a-mu
  dim=min(32,a.shape[1]) if kind=='parts' else 96
  U=torch.linalg.eigh((a.double().T@a.double())/len(a))[1][:,-dim:].float().contiguous()
  f=a@U;books=[]
  if kind!='cont':
   for k in ([512]+[256]*5 if kind=='rvq' else [sz*(2 if g==0 and kind=='parts' else 1)]):
    c=fitvq(f,k);books.append(c)
    f=f-c[nearest(f,c)]
  code.append(dict(idx=idx,mu=mu,U=U,books=books))
 return dict(steps=steps,kind=kind,code=code)
def encode(x,model):
 a=x.view(-1,model['steps'],54);tokens=[];features=[]
 for d in model['code']:
  f=(a[:,:,d['idx']].flatten(1)-d['mu'])@d['U']
  if not d['books']:features.append(f)
  for c in d['books']:
   i=nearest(f,c);tokens.append(i);f=f-c[i]
 return torch.stack(tokens,1) if tokens else features[0]
def decode(tokens,model):
 a=torch.empty(len(tokens),model['steps'],54,device=tokens.device)
 k=0
 for d in model['code']:
  f=tokens if not d['books'] else 0
  for c in d['books']:
   f=f+c[tokens[:,k].long()];k+=1
  a[:,:,d['idx']]=(f@d['U'].T+d['mu']).view(len(a),model['steps'],-1)
 return a
def make():
 torch.manual_seed(727)
 x=inputs(torch.from_numpy(np.load(P/'train.npy')).cuda())
 ids=torch.from_numpy(np.load(P/'train_ids.npy')[:,0]).cuda()
 for kind,sz,steps,name in [('cont',0,4,'cont'),('parts',256,4,'parts'),('whole',1024,4,'whole'),('parts',64,4,'small'),('parts',256,8,'long'),('rvq',256,4,'rvq')]:
  start=time.time()
  model=learn(x,steps,kind,sz)
  usage=[]
  if sz:
   t=torch.cat([encode(a,model) for a in x.split(1000)])
   src=ids.repeat_interleave(120//steps)
   for i,c in enumerate([c for d in model['code'] for c in d['books']]):
    k=len(c);count=torch.bincount(t[:,i],minlength=k).float()
    p=count/count.sum()
    presence=torch.zeros((int(src.max())+1,k),device='cuda',dtype=torch.bool)
    presence[src,t[:,i]]=True
    spread=presence.sum(0)
    usage.append(dict(k=k,used=int((count>0).sum()),perplexity=float(torch.exp(-torch.special.xlogy(p,p).sum())),songs_median=int(spread.median()),reused=float((spread>=10).float().mean())))
   np.save(P/(name+'_train.npy'),t.short().cpu().numpy())
  torch.save(model,H/(name+'.pt'))
  (H/(name+'_usage.json')).write_text(json.dumps(usage,indent=2))
  print(name,time.time()-start,usage,flush=True)
if __name__=='__main__':make()
