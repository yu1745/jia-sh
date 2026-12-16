from pathlib import Path
import sys,time,math,copy,json,functools
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R.parent/'sixh'),str(R.parent/'dense')]
from common import *
from model import NewModel
from train_dense import Dense
torch.set_num_threads(3)
def teacher():
 m=Dense(True)
 m.load_state_dict(torch.load(R.parent/'dense/part240.pt',map_location='cpu',weights_only=True))
 return m.eval().requires_grad_(False).cuda()
class Output(nn.Module):
 def __init__(self):
  super().__init__()
  self.input=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,256),nn.GELU())
  self.mix=nn.Sequential(nn.Conv1d(256,256,5,padding=2),nn.GroupNorm(16,256),nn.GELU(),nn.Conv1d(256,256,3,padding=1))
  self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32))
 def forward(self,x):
  a=self.input(x)
  return self.out(a+self.mix(a.transpose(1,2)).transpose(1,2))
def student(pre=True):
 m=NewModel('perspective')
 if pre:m.load_state_dict(torch.load(H/'best.pt',map_location='cpu',weights_only=True)['state'])
 for k in ['head','detail','smooth','residual','camera_proj','camera_net','camera_out','correction']:delattr(m,k)
 m.semantic=Output()
 return m.cuda().to(memory_format=torch.channels_last)
@functools.lru_cache(maxsize=1200)
def rig(i):
 path=(P/'motion' if i>=10000 else W/'scale10k')/f'{i}.bin'
 return np.fromfile(path,'f').reshape(-1,17,3)
def context(c):
 seq=rig(c['id'])
 j=seq[(np.arange(240)+c['start']-68).clip(0,len(seq)-1)]
 return (j-j[68,11])@camera(c).T.astype('f')
def targets(cs):
 return torch.from_numpy(np.stack([context(c) for c in cs]))
class RGB(Reader):
 def read(self,t,ids,ix):
  for key in ids:
   if key not in self.labels:
    cs=manifest(shard(*key))
    assert not any(c['id'] in banned or c.get('shift') for c in cs)
    y=targets(cs)
    j,c,u=torch.load(P/'packed'/f'{key[0]}{key[1]:03}.pt',map_location='cpu',weights_only=True)
    view=y[:,68:168];delta=center(view).squeeze(2)
    assert (local(view)-j).abs().max()<.0001 and (delta-delta[:,:1]-c).abs().max()<.0001
    self.labels[key]=(y,)
  return super().read(t,ids,ix)
banned={r['id'] for r in json.loads((H/'sources.json').read_text()) if r['role']!='train'}|{11,12,15}
def dataset_rgb(role,count):
 excluded=set(json.loads((H/'exclude.json').read_text())[role]);xs=[];cs=[]
 for i in range(count):
  s=shard(role,i)
  jobs=manifest(s);ix=[k for k,c in enumerate(jobs) if c['id'] not in excluded]
  xs.append(np.load(s.with_suffix('.npy'))[ix]);cs.extend(jobs[k] for k in ix)
 return torch.from_numpy(np.concatenate(xs)),targets(cs),cs
def encode(m,x):return F.normalize(m(x.float()/127.5-1),dim=-1)
@torch.no_grad()
def evaluate(m,t,data):
 m.eval()
 x,y,_=data
 p=torch.cat([encode(m,a.cuda()) for a in x.split(8)])
 q=t(y.cuda())[:,17:42]
 sim=p@q.transpose(1,2)
 return [(p*q).sum(-1).mean().item(),(sim.argmax(2)==torch.arange(25,device='cuda')).float().mean().item()]
def fit(steps=2400):
 torch.manual_seed(2190)
 t=teacher();m=student();ema=copy.deepcopy(m).requires_grad_(False).eval()
 live=[p for p in m.state_dict().values() if p.is_floating_point()]
 avg=[p for p in ema.state_dict().values() if p.is_floating_point()]
 opt=torch.optim.AdamW([dict(params=[p for k,p in m.named_parameters() if not k.startswith('semantic.')],lr=torch.tensor(.00001,device='cuda')),dict(params=m.semantic.parameters(),lr=torch.tensor(.0001,device='cuda'))],weight_decay=.025,capturable=True,fused=True)
 reader=RGB();plan=dict(old=-40,train=-70,extra=-70,travel=-80,diverse=-80)
 dev=dataset_rgb('dev',3)
 buf=torch.empty((8,*SHAPE),device='cuda',dtype=torch.uint8);j=torch.empty(8,240,17,3,device='cuda')
 idx=torch.tensor(swap,device='cuda');sign=torch.tensor([-1.,1.,1.],device='cuda')
 labels=torch.arange(200,device='cuda');stat=torch.zeros(3,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  r=torch.rand(6,8,1,1,1,1,device='cuda')
  flip=r[0]<.5
  x=torch.where(flip,buf.flip(3),buf).float()/127.5-1
  gain=(r[1:4].flatten(1).T.contiguous().repeat(1,4).reshape(8,1,1,1,12)-.5)*.32
  x=((x+1)*(1+gain+(r[4]-.5)*.4)-1+(r[5]-.5)*.25).clamp(-1,1)
  q=t(torch.where(flip.squeeze(-1),j.index_select(2,idx)*sign,j))[:,17:42]
  p=F.normalize(m(x),dim=-1)
  score=p.flatten(0,1)@q.flatten(0,1).T
  cos=score.diag().mean()
  loss=1-cos+.12*F.cross_entropy(score/.08,labels)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
  stat.add_(torch.stack([loss.detach(),cos.detach(),(score.argmax(1)==labels).float().mean()]))
 best=-1;log=[];start=time.time()
 print('dev',len(dev[0]),evaluate(m,t,dev),flush=True)
 for i,(x,(y,)) in reader.iterate(plan,0,steps,2190):
  buf.copy_(x,non_blocking=True);reader.done[i%3].record();j.copy_(y)
  f=min((i+1)/120,1)*(.15+.85*math.cos(math.pi*i/steps/2)**2)
  for group,lr in zip(opt.param_groups,[.000052,.0012]):group['lr'].fill_(lr*f)
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  n=i+1
  if n%10==0:
   with torch.no_grad():torch._foreach_lerp_(avg,live,max(10/n,.08))
  if n%100==0:
   row=dict(step=n,train=(stat/100).tolist(),seconds=round(time.time()-start,1))
   assert stat.isfinite().all();stat.zero_()
   if n%400==0 or n==100:
    row['dev']=evaluate(ema,t,dev)
    if row['dev'][0]>best:
     best=row['dev'][0];atomic(R/'student.pt',dict(state=ema.state_dict(),step=n,metrics=row['dev']))
   print(row,flush=True);log.append(row);atomic(R/'curve.json',log)
 print('verified',len(reader.labels)*100,flush=True);reader.pool.shutdown()
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):fit()
