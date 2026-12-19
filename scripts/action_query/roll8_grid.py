"""Spatially resolved roll branch with 30-token global temporal attention."""
from roll8_fit import torch,np,dataset,dest,copy,json
from torch import nn

def pool(x):
 return x.reshape(-1,30,12,2,7,2,768).mean((3,5)).flatten(2,3)

class GridRoll(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,32),nn.GELU())
  self.spatial=nn.Sequential(nn.Linear(84*32,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15))
  self.motion=nn.Linear(256,128)
  self.pos=nn.Parameter(torch.randn(1,30,128)*.03)
  self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(128,4,256,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,8))
 def forward(self,x):
  f=self.spatial(self.proj(x).flatten(2))
  z=self.motion(torch.cat([f,f-f.mean(1,keepdim=True)],2))+self.pos
  return self.head(self.blocks(z)).flatten(1).float().tanh()

@torch.no_grad()
def pred(m,x):
 m.eval()
 with torch.autocast('cuda',dtype=torch.bfloat16):return torch.cat([m(z) for z in x.split(8)])

def fit(seed,x,y,view):
 torch.manual_seed(seed)
 m=GridRoll().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.00045,weight_decay=.03,fused=True)
 best=99;log=[]
 for step in range(1,601):
  ids=(2*torch.randint(112,(5,1),device='cuda')+torch.arange(2,device='cuda')).flatten()
  m.train();opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[ids])
  t=y[ids];err=p-t
  loss=(err.square()*(1+t.abs())*(1+view[ids].deg2rad().sin().square())).mean()
  loss+=.35*(err[::2]-err[1::2]).square().mean()+.25*(err[:,6:]-err[:,:-6]).square().mean()+.2*p.diff(dim=1).square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%75==0:
   d=float((pred(m,x[224:256])-y[224:256]).abs().mean()*25)
   print(seed,step,round(d,3),flush=True);log.append((step,d))
   if d<best:best=d;state=copy.deepcopy(m.state_dict())
 m.load_state_dict(state)
 torch.save(state,dest/f'grid{seed}.pt')
 (dest/f'grid{seed}.json').write_text(json.dumps(log))
 return pred(m,x[256:]).cpu().numpy()*25

if __name__=='__main__':
 torch.set_num_threads(4)
 x,y,view,_=dataset()
 a=torch.empty((288,30,84,768),device='cuda',dtype=torch.float16)
 for i in range(0,len(x),4):a[i:i+4]=pool(x[i:i+4].cuda())
 del x
 y=y[:,:,0]*2-1
 p=np.mean([fit(s,a,y,view) for s in [11,23,37]],0)
 np.save(dest/'grid.npy',p)
