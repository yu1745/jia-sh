from pathlib import Path
import numpy as np,torch,math,time,json,sys
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;O=H.parent;W=O.parent/'work';P=W/'axes32'
sys.path.insert(0,str(O/'motion'))
from motion import ortho,six,angle,normed
torch.set_num_threads(3)
class Decoder(nn.Module):
 def __init__(self,width=192,layers=4):
  super().__init__()
  self.proj=nn.Linear(32,width)
  self.timing=nn.Parameter(torch.randn(1,60,width)*.02)
  self.local=nn.Sequential(nn.Conv1d(width,width,5,padding=2),nn.GroupNorm(12,width),nn.GELU(),nn.Conv1d(width,width,3,padding=1))
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(width,width//32,width*8//3,.08,'gelu',batch_first=True,norm_first=True) for i in range(layers)])
  self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,36))
 def forward(self,z):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=self.proj(z*5)+self.timing
   v=v+self.local(v.transpose(1,2)).transpose(1,2)
   a=self.head(self.blocks(v)).float().reshape(-1,240,9)
  step=a[...,6:]*.024
  p=step.cumsum(1)
  return p-p[:,:1],a[:,:,:6]
def loadset(split):
 emb=np.load(O/f'dense/part_{split}_8s.npz')
 ix=emb['vmd_frame'];x=emb['embedding']
 ids=np.load(W/f'lexicon/{split}_ids.npy')
 a=np.load(W/f'lexicon/{split}.npy',mmap_mode='r')
 assert np.array_equal(ix[::30],ids)
 assert np.all(ix.reshape(-1,30,2)[:,:,1]==ids[:,1:]+4*np.arange(30))
 y=a[:,:,51:].copy().reshape(-1,4,12)
 gap=(ix[1:,0]!=ix[:-1,0])|(np.diff(ix[:,1])!=4)|(np.linalg.norm(y[1:,0,:3]-y[:-1,-1,:3],axis=1)>.15)
 breaks=np.r_[0,np.flatnonzero(gap)+1,len(ix)]
 start=np.concatenate([np.arange(i,j-59,1 if split=='train' else 60) for i,j in zip(breaks,breaks[1:])])
 assert len(start)>0
 print(split,len(start),len(np.unique(ix[start,0])),flush=True)
 return tuple(torch.as_tensor(v,device='cuda') for v in [x.astype('f'),y,start])
def batch(data,ids):
 x,y,_=data
 i=ids[:,None]+torch.arange(60,device='cuda')
 a=y[i].flatten(1,2)
 return x[i],a[:,:,:3]-a[:,:1,:3],a[:,:,3:].unflatten(-1,(3,3))
@torch.no_grad()
def score(m,data):
 m.eval();rows=[]
 for ids in data[2].split(128):
  x,p,r=batch(data,ids)
  q,a=m(x)
  err=angle(ortho(a),r)
  rows.append(torch.column_stack([err.mean(1),(err>90).float().mean(1)*100,(q-p).abs().mean(1)*1000,(normed(p)-normed(q)).abs().mean((1,2))]))
 m.train()
 return dict(zip(['rotation_deg','over90_pct','x_mm','y_mm','depth_mm','norm_mae'],torch.cat(rows).mean(0).tolist()))
def train(steps=6000,out=H,width=192,layers=4,visual=None):
 out.mkdir(exist_ok=True)
 torch.manual_seed(1216)
 if not visual:tr=loadset('train');dev=loadset('dev')
 if visual:
  tr,dev=visual('train'),visual('dev')
 m=Decoder(width,layers).cuda()
 print(out,sum(v.numel() for v in m.parameters()),flush=True)
 lr=torch.tensor(.0001,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.02)
 stat=torch.zeros(1,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  z,p,r=batch(tr,tr[2][torch.randint(len(tr[2]),(64,),device='cuda')])
  noise=torch.randn_like(z)*torch.rand(64,1,1,device='cuda')*.145
  if not visual:z=F.normalize(z+noise)
  q,a=m(z)
  dr=a-six(r);dp=q-p
  loss=dr.abs().mean()*2+dp.abs().mean()*.9+dr.diff(dim=1).abs().mean()*.6+dp.diff(dim=1).abs().mean()*8+.18*(normed(q)-normed(p)).abs().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  stat.add_(loss.detach())
 start=time.time();best=1e6;log=[]
 for i in range(steps):
  lr.fill_(.00055*min((i+1)/200,1)*(.08+.92*math.cos(math.pi*i/steps/2)**2))
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  if (i+1)%500==0:
   d=score(m,dev);s=d['rotation_deg']+25*d['norm_mae']
   row=dict(step=i+1,loss=stat.item()/500,seconds=time.time()-start,dev=d);stat.zero_()
   print(row,flush=True);log.append(row)
   if s<best:
    best=s;torch.save(dict(state=m.state_dict(),step=i+1,width=width,layers=layers),out/'decoder.pt')
 ck=torch.load(out/'decoder.pt',weights_only=True);m.load_state_dict(ck['state'])
 test=score(m,loadset('test'));print(test)
 (out/'training.json').write_text(json.dumps(dict(log=log,best=ck['step'],test=test),indent=2))
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):train()
