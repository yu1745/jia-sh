from pathlib import Path
import numpy as np,sys,json,time,math,torch
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;W=H.parents[1]/'work';D=W/'lexicon';P=W/'dense'
sys.path.insert(0,str(H.parent/'verbs'))
from learn import Net
def tracks(part):
 ids=np.load(D/(part+'_ids.npy'));x=np.load(D/(part+'.npy'),mmap_mode='r')
 gap=(ids[1:,0]!=ids[:-1,0])|(np.diff(ids[:,1])!=120)
 step=np.linalg.norm(x[1:,0,:51].reshape(-1,17,3).mean(1)-x[:-1,-1,:51].reshape(-1,17,3).mean(1),axis=1)
 for ix in np.split(np.arange(len(x)),np.where(gap|(step>.22))[0]+1):
  yield *ids[ix[0]],x[ix,:,:51].copy().reshape(-1,17,3)
def bank(part):
 ids=[];valid=[];xs=[];offset=0
 for k,start,x in tracks(part):
  if len(x)<672:continue
  t=np.arange(336,len(x)-335,4 if part=='train' else 120)
  ids.extend([(k,start+i) for i in t])
  valid.append(t+offset);xs.append(x);offset+=len(x)
 return torch.from_numpy(np.concatenate(xs)).cuda(),torch.tensor(np.concatenate(valid),device='cuda'),np.asarray(ids)
def frames(x,mid,n,rate=1.,shift=0.):
 t=torch.arange(n,device=x.device)-(n-1)/2
 u=t[None]*rate+shift-.5
 i=u.floor().long();f=(u-i)[:,:,None,None];i=i+mid[:,None]
 return torch.lerp(x[i],x[i+1],f)
def interp(z,delta):
 t=delta/4+(z.shape[1]-1)/2
 i=t.long().clamp(0,z.shape[1]-2);ix=torch.arange(len(z),device=z.device)[:,None]
 return F.normalize(torch.lerp(z[ix,i],z[ix,i+1],(t-i).unsqueeze(-1)),dim=-1)
class Dense(nn.Module):
 def __init__(self,attention=False):
  super().__init__()
  groups=[[0,3,4,5,6,11,12],[5,7,9],[6,8,10],[11,13,15],[12,14,16],[17]]
  self.register_buffer('order',torch.tensor([k for g in groups for k in g]))
  self.parts=nn.ModuleList(nn.Linear(12*len(g),16) for g in groups)
  self.local=nn.Sequential(nn.Conv1d(96,96,5,padding=2,groups=6),nn.GELU(),nn.Conv1d(96,96,5,padding=2,groups=6))
  if attention:
   self.part_attn=nn.TransformerEncoderLayer(16,2,48,0.,'gelu',batch_first=True,norm_first=True)
   self.cross=nn.TransformerEncoderLayer(16,2,48,0.,'gelu',batch_first=True,norm_first=True)
   self.types=nn.Parameter(torch.randn(1,1,6,16)*.05)
  self.mix=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,128))
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(128,4,256,0.,'gelu',batch_first=True,norm_first=True) for i in range(3)])
  self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,32))
 def forward(self,x):
  center=(x[:,:,5:7].mean(2,True)+x[:,:,11:13].mean(2,True))*.5
  g=torch.cat([x-center,center],2).index_select(2,self.order)
  # Velocities, no static coordinates or prescribed cut locations.
  v=torch.diff(g,dim=1,prepend=g[:,:1])*30
  v=v.unflatten(1,(-1,4)).transpose(2,3).flatten(3).split([7,3,3,3,3,1],2)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=torch.cat([p(q.flatten(2)) for q,p in zip(v,self.parts)],-1)
   z=h+self.local(h.transpose(1,2)).transpose(1,2)
   if hasattr(self,'part_attn'):
    b,t,_=z.shape
    g=z.view(b,t,6,16)+self.types
    g=self.part_attn(g.transpose(1,2).reshape(-1,t,16)).view(b,6,t,16).transpose(1,2)
    z=self.cross(g.reshape(-1,6,16)).reshape(b,t,96)
   a=self.blocks(self.mix(z))
   out=self.head(a)
  return F.normalize(out.float(),dim=-1)
def train(n,x,loc,teacher,steps=2400,b=64,attention=False):
 torch.manual_seed(607)
 m=Dense(attention).cuda()
 lr=torch.tensor(.0002,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.025,fused=True,capturable=True)
 rng=torch.Generator(device='cuda').manual_seed(594)
 # Identical batches, time targets, perturbations and update counts for every window.
 plan=torch.randint(len(loc),(steps,b),generator=rng,device='cuda')
 rates=torch.rand(steps,b,2,1,generator=rng,device='cuda')*.6+.7
 shift=torch.rand(steps,b,2,1,generator=rng,device='cuda')*30-15
 gain=torch.rand(steps,b,2,1,17,1,generator=rng,device='cuda')*.38+.81
 amp=torch.rand(steps,b,2,1,1,1,generator=rng,device='cuda')*.8+.6
 offsets=torch.arange(-24,25,8,device='cuda')[None]
 tick=torch.zeros(1,device='cuda',dtype=torch.long)
 labels=torch.arange(b*7,device='cuda');stats=torch.zeros(3,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  mid=loc[plan[tick][0]]
  r=rates[tick].reshape(-1,1);s=shift[tick].reshape(-1,1)
  a=frames(x,mid.repeat_interleave(2),n,r,s)
  a=a*gain[tick].reshape(-1,1,17,1)*amp[tick].reshape(-1,1,1,1)
  z=m(a)
  pair=interp(z,(offsets-s)/r).reshape(b,2,7,32)
  p,q=[v.flatten(0,1) for v in pair.unbind(1)]
  score=p@q.T
  contrast=(F.cross_entropy(score/.085,labels)+F.cross_entropy(score.T/.085,labels))*.5
  with torch.no_grad():
   key=teacher(frames(x,mid,48)[:,::2]);sim=key@key.T
  # Soft self-distillation across examples; the teacher never receives root labels.
  y=F.normalize(pair[:,:,3].mean(1))
  teach=F.kl_div((y@y.T/.19).log_softmax(1),(sim/.19).softmax(1),reduction='batchmean')
  loss=contrast+.35*teach
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
  stats.add_(torch.stack([loss.detach(),contrast.detach(),(score.argmax(1)==labels).float().mean()]))
 start=time.time()
 for i in range(steps):
  tick.fill_(i);lr.fill_(.00055*min((i+1)/150,1)*(.08+.92*math.cos(math.pi*i/steps/2)**2))
  if i<10:step()
  else:
   if i==10:
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
   graph.replay()
  if (i+1)%300==0:
   print(n,i+1,(stats/300).tolist(),time.time()-start,flush=True)
   assert stats.isfinite().all()
   stats.zero_()
 torch.save(m.state_dict(),H/(f'part{n}.pt' if attention else f'w{n}.pt'))
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):
  x,loc,ids=bank('train');print(len(loc),len(np.unique(ids[:,0])),flush=True)
  teacher=Net().cuda().eval().requires_grad_(False)
  teacher.load_state_dict(torch.load(H.parent/'verbs/encoder3600.pt',weights_only=True))
  if 'part' in sys.argv:train(240,x,loc,teacher,attention=True)
  else:
   for n in (120,240,480):train(n,x,loc,teacher)
