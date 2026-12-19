from action_cache_paths import action_cache
from knee_features import np,torch,seeds,src,d
from torch import nn
dest=src.parent/'roll'
def grid(z):
 # Each video token covers two frames. Keep the four center tokens and pool vertical neighbors.
 return z.reshape(-1,10,24,14,768)[:,3:7].reshape(-1,4,12,2,7,2,768).float().mean((1,3,5))
class Spatial(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,64),nn.GELU())
  self.query=nn.Parameter(torch.randn(1,1,64)*.1)
  self.read=nn.MultiheadAttention(64,4,batch_first=True)
  self.pos=nn.Parameter(torch.randn(1,84,64)*.05)
  self.head=nn.Sequential(nn.Linear(64*84+64,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
 def forward(self,x):
  f=self.proj(x).reshape(-1,84,64)
  q,weights=self.read(self.query.expand(len(x),1,-1),f+self.pos,f)
  return self.head(torch.cat([(f*(.5+42*weights.transpose(1,2))).flatten(1),q[:,0]],1)).flatten().tanh()
def run():
 torch.set_num_threads(4)
 xx=[];yy=[]
 for i in range(64):
  with np.load(action_cache('roll')/f'{i}.npz') as a:
   xx.append(grid(torch.from_numpy(a['z']).cuda()))
   yy.append(a['y'][:,4]*2-1)
 # Include upright negatives from natural training data only.
 for i in range(44):
  with np.load(action_cache('natural_scene')/f'{i}.npz') as a:
   xx.append(grid(torch.from_numpy(a['z'][0]).cuda()))
   yy.append(np.zeros(12,'f'))
 x=torch.cat(xx);y=torch.tensor(np.concatenate(yy),device='cuda')
 preds=[]
 for s in seeds:
  torch.manual_seed(s)
  m=Spatial().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00065,weight_decay=.04,fused=True)
  for step in range(401):
   ix=torch.cat([torch.randint(288,(16,)),384+torch.randint(264,(4,))])
   idx=(2*ix[:,None]+torch.arange(2)).flatten().cuda()
   pred=m(x[idx]);err=pred-y[idx]
   loss=err.square().mean()+.25*(err[::2]-err[1::2]).square().mean()
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  torch.save(m.state_dict(),dest/f'C{s}.pt')
  with torch.no_grad():preds.append(m.eval()(x).cpu().numpy()*25)
  print(s,loss.item(),flush=True)
 a=np.mean(preds,0);b=y.cpu().numpy()*25
 for lo,hi in [(0,576),(576,768),(768,len(a))]:
  sl=slice(lo,hi);active=abs(b[sl])>=5
  print(lo,abs(a[sl]-b[sl]).mean(),a[sl].std(),(a[sl][active]*b[sl][active]>0).mean() if active.any() else '-')
 np.savez(dest/'spatial.npz',p=preds,y=b)
if __name__=='__main__':run()
