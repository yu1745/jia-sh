from pathlib import Path
import numpy as np, torch, json
from sklearn.metrics import average_precision_score
from scipy.ndimage import gaussian_filter1d
p=Path(__file__).resolve().parent
cache=p.parents[1]/'cache/v4_waist/vit_probe';out=p/'vit_probe'
torch.set_num_threads(5)
def read(k):return np.stack([np.load(cache/f'{i}.npz')[k] for i in range(128)])
def corr(p,h):return np.corrcoef(p.ravel(),h.ravel())[0,1]
def fit(x,y,n):
 # Held out prefixes 0..n-1, select ridge on next 16 or 64 windows.
 h=x.shape[1];m=16 if n==32 else 34
 xx=torch.as_tensor(x,dtype=torch.float32,device='cuda').flatten(0,1)
 yy=torch.as_tensor(y,dtype=torch.float32,device='cuda').reshape(len(y)*h,-1)
 mu=xx[n*h:].mean(0);xx=(xx-mu)/xx[n*h:].std(0).clamp_min(.0001)
 def solve(first,reg):
  u=xx[first*h:];a=u.T@u
  a.diagonal().add_(len(u)*reg)
  return torch.linalg.solve(a,u.T@yy[first*h:])
 best=1e9
 for reg in [.1,1,10,100]:
  err=(xx[n*h:(n+m)*h]@solve(n+m,reg)-yy[n*h:(n+m)*h]).square().mean().item()
  if err<best:best=err;choice=reg
 z=xx[:n*h]@solve(n,choice)
 return z.cpu().numpy().reshape(n,h,-1)
def temporal(x):
 return x-gaussian_filter1d(x,13.5*x.shape[1]/240,axis=1,mode='nearest')
def summary(p,h,th):
 a=abs(h)>=th;err=abs(p-h)
 return dict(r=corr(p,h),direction=float((p[a]*h[a]>0).mean()),coverage=float(a.mean()),mae=err.mean(),zero=abs(h).mean(),gain=abs(p[a]).mean()/abs(h[a]).mean(),ap=average_precision_score(a.ravel(),abs(p).ravel()),shift=corr(np.roll(p,p.shape[1]//2,axis=1),h))
def pairs():
 results={}
 ya=read('atarget');yb=read('btarget');ang=read('angle')
 for k in ['rgb','4','8','12','norm','pool']:
  a=read('a'+k);b=read('b'+k)
  L=a.shape[1]
  a=a.reshape(len(a),L,-1).astype('f');b=b.reshape(len(b),L,-1).astype('f')
  def reduce(y):return y.reshape(128,L,-1).mean(2)
  h=reduce(ang);d=reduce(yb-ya)
  diff=b-a
  delta=fit(diff,h,32)[:,:,0]
  single=fit(temporal(b),reduce(yb),32)[:,:,0]
  r=dict(pair=summary(delta,h[:32],12),single=summary(single,reduce(yb)[:32],.35),change=corr(np.linalg.norm(diff,axis=2)[:32],abs(h[:32])))
  print(k,[(name,[round(float(v),3) for v in m.values()]) for name,m in list(r.items())[:2]],round(r['change'],3),flush=True)
  results[k]=r
  np.savez(out/f'{k}.npz',p=delta,h=h[:32],single=single,y=reduce(yb)[:32])
 (out/'results.json').write_text(json.dumps(results,default=float,indent=2))
if __name__=='__main__':pairs()
