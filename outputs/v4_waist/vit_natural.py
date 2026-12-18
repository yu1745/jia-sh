from vit_read import *
from torch import nn
from sklearn.metrics import precision_recall_curve
W=p.parents[1]/'work'
d=np.load(W/'semantic_v4/labels.npz')
q=np.loadtxt(p/'quarantine.csv',delimiter=',');keep=(q[:,2]==0)&(q[:,3]<10)
ix=np.r_[np.flatnonzero(keep[1238:])+1238,np.flatnonzero(keep[1196:1238])+1196,np.flatnonzero(keep[:1196])]
ids=d['ids'][ix];assert not set(ids[:159])&set(ids[159:])
y=d['labels'][ix,:,13]
print(len(ix),len(np.unique(ids[:159])),(abs(y[:159])>=.35).mean())
file=cache/'natural.npy'
if not file.exists():
 a=[]
 for i in ix:
  x=np.load(W/'jepa/probe'/f"vj{d['idx'][i]}.npy").reshape(60,12,7,768)
  a.append(np.stack([x[:,r:r+2,c:c+2].mean((1,2),dtype=np.float32) for r in [4,6] for c in [2,4]],1).reshape(60,-1))
 np.save(file,np.array(a,'e'))
x=np.load(file).astype('f')
t=temporal(x)
z=fit(t,y,159).reshape(159,240)
print('ridge',summary(z,y[:159],.35))
class Twist(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Sequential(nn.Linear(6144,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3))
  self.net=nn.Sequential(*[nn.Sequential(nn.Conv1d(128,128,3,padding=i,dilation=i),nn.GroupNorm(8,128),nn.GELU(),nn.Dropout(.2)) for i in [1,2,4]],nn.Conv1d(128,4,1))
 def forward(self,x):
  return self.net(self.proj(x).transpose(1,2)).transpose(1,2).reshape(len(x),240)
def score(v,h):
 b=abs(h)>=.35
 return average_precision_score(b.ravel(),v.ravel())
def run(seed,control=False):
 torch.manual_seed(seed)
 m=Twist().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0005)
 target=torch.tensor(abs(y)>=.35,device='cuda').float()
 if control:target[193:]=target[193:][torch.randperm(len(y)-193)]
 best=-1
 for step in range(600):
  i=torch.randint(193,len(y),(24,),device='cuda')
  opt.zero_grad()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=m(X[i]);loss=nn.functional.binary_cross_entropy_with_logits(v,target[i],pos_weight=weight)
  loss.backward();opt.step()
  if step%50==49:
   m.eval()
   with torch.no_grad():s=score(m(X[159:193].float()).cpu().numpy(),y[159:193])
   if s>best:
    best=s;state={k:v.detach().clone() for k,v in m.state_dict().items()};at=step+1
   m.train()
 m.load_state_dict(state);m.eval()
 with torch.no_grad():val=torch.cat([m(v.float()).sigmoid().cpu() for v in X[:193].split(32)]).numpy()
 a,b,th=precision_recall_curve((abs(y[159:193])>=.35).ravel(),val[159:].ravel())
 cut=th[np.argmax(2*a[:-1]*b[:-1]/(a[:-1]+b[:-1]+1e-8))]
 v=val[:159];g=abs(y[:159])>=.35
 print(seed,control,at,best,score(v,y[:159]),score(np.roll(v,120,1),y[:159]),cut,g[v>=cut].mean(),(v[g]>=cut).mean())
 np.save(out/f'natural_{seed}_{control}.npy',v)
 torch.save(state,out/f'natural_{seed}_{control}.pt')
X=torch.cat([torch.from_numpy(((a-a[193:].mean((0,1)))/a[193:].std((0,1)).clip(.0001)).astype('e')) for a in [x,t]],2).cuda()
weight=torch.tensor(20.,device='cuda')
for seed in [11,23,37]:run(seed)
run(11,True)
