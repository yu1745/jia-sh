from angle_layers import *
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
import csv
B,V,M,A=np.indices((8,3,12,9)).reshape(4,-1)
T=amps[A];U=M//4;J=M%4
def folds(kind):
 tests={'body':[B],'motion':[U],'both':[B,U],'tempo':[B,J],'view':[B,V],'interp':[B,U],'strict':[B,U,J]}[kind]
 codes=np.stack(tests,1)
 for key in np.unique(codes,axis=0):
  tr=(codes!=key).all(1);te=(codes==key).all(1)
  if kind=='interp':tr&=A%2==0;te&=A%2==1
  assert not (tr&te).any()
  yield tr,te
def readout(x,kind):
 p=np.full(len(T),np.nan)
 for tr,te in folds(kind):
  mu=x[tr].mean(0);sd=x[tr].std(0).clip(1e-7)
  a=(x[tr]-mu)/sd
  gram=a.T@a
  gram.flat[::len(gram)+1]+=.1*len(a)
  beta=solve(gram,a.T@(T[tr]-20),assume_a='pos',check_finite=False)
  p[te]=20+((x[te]-mu)/sd)@beta
 assert np.array_equal(np.isfinite(p),A%2==1 if kind=='interp' else np.ones(len(T),bool))
 return p
def metrics(p):
 mask=np.isfinite(p)
 d=p[mask]-T[mask];v=p[mask].reshape(-1,4 if not mask.all() else 9)
 return dict(mae=abs(d).mean(),r=np.corrcoef(p[mask],T[mask])[0,1],exact=(np.clip(np.rint(p[mask]/5),0,8)*5==T[mask]).mean(),within5=(abs(d)<=5).mean(),ordered=(np.diff(v,axis=1)>0).mean(),ordered10=(v[:,2:]>v[:,:-2]).mean(),span=(v[:,-1]-v[:,0]).mean())
def run():
 x=np.empty((12,8,3,12,9,1872),'f');pix=np.empty((8,3,12,9))
 errors=[]
 for i,b in enumerate(bodies):
  for j,v in enumerate(views):
   for k,a in enumerate(amps):
    with np.load(C/f'{b}_{v}_{a}.npz') as raw:
     x[:,i,j,:,k]=raw['z'];pix[i,j,:,k]=raw['pix']
     errors.append([raw['err'],raw['slip']])
 print('max errors',np.max(errors,0),flush=True)
 x=x.reshape(12,len(T),1872)
 rows=[];pred={}
 for source,arr,modes in [('pixel',pix.reshape(1,-1,1),['both','strict']),('rms',x[:,:,:768],['body','motion','both','tempo','view','interp','strict']),('mean',x[:,:,1104:],['both']),('map',x[:,:,768:1104],['both'])]:
  for n,data in enumerate(arr):
   for mode in modes:
    p=readout(data.astype(float),mode)
    z=metrics(p);pred[f'{source}_{n+1}_{mode}']=p
    rows.append(dict(source=source,layer=n+1,mode=mode,**z))
    if mode=='both':print(source,n+1,*np.round(list(z.values()),3),flush=True)
 np.savez(D/'pred.npz',**pred)
 with (D/'scores.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
 with threadpool_limits(limits=4):run()
