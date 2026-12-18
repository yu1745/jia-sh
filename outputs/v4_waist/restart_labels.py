"""Offline v1. One channel for signed excursion, another for sustained reversing amplitude."""
from pathlib import Path
import numpy as np,json,sys
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d,minimum_filter1d
from scipy.signal import find_peaks
H=Path(__file__).resolve().parent
R=H.parents[1];W=R/'work';D=H/'restart';C=R/'cache/v4_waist/restart'
for z in [D,C]:z.mkdir(parents=True,exist_ok=True)
q=np.loadtxt(H/'quarantine.csv',delimiter=',')
ok=(q[:,2]==0)&(q[:,3]<10)
ix=np.r_[np.flatnonzero(ok[1238:])+1238,np.flatnonzero(ok[1196:1238])+1196,np.flatnonzero(ok[:1196])]
lab=np.load(W/'semantic_v4/labels.npz')
ids=lab['ids'][ix]
assert len(ix)==1263 and not set(ids[:159])&set(ids[159:]) and not set(ids[159:193])&set(ids[193:])
def smooth(x,s):return gf(x,s,mode='nearest')
def ramp(x,l,r):
 t=np.clip((x-l)/(r-l),0,1);return t*t*(3-2*t)
def score_angles(hip,chest,visibility=1.):
 # Use the same noncausal 240-frame context as the network.
 h=smooth(hip,0.72);c=smooth(chest,0.72)
 a,b=np.diff(h),np.diff(c)
 shared=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
 u=h-np.r_[0.,np.cumsum(shared)]
 # Local extrema with two-sided support prevent monotonic travel becoming a periodic twist.
 # Half the smaller excursion on either side is the swing amplitude. No extrapolation across long rests.
 env=np.zeros_like(u)
 t=np.arange(len(u))
 for sign in [1,-1]:
  peaks,info=find_peaks(sign*u,distance=4,prominence=3.,wlen=73)
  for k,prom in zip(peaks,info['prominences']):
   amp=min(1.,prom/72)*ramp(prom,3,9)
   env=np.maximum(env,amp*(1-ramp(abs(t-k),7,17)))
 # A still pose and chest-only rotation cannot cause a strong score.
 span=maximum_filter1d(h,19,mode='nearest')-minimum_filter1d(h,19,mode='nearest')
 gate=ramp(span,2.,7.)*ramp(visibility,.30,.68)
 strength=smooth(env*gate,1.3)
 excursion=(u-smooth(u,21.6))/36
 phase=np.clip(excursion,-1.,1.)*gate
 return np.stack([phase,strength],-1)
def score(j):
 def get(k):
  v=j[:,k]-j[:,k+1]
  return np.rad2deg(np.unwrap(np.arctan2(-v[:,2],v[:,0]))),np.hypot(v[:,0],v[:,2])/np.maximum(np.linalg.norm(v,axis=1),1e-6)
 h,g=get(11);c,_=get(5)
 return score_angles(h,c,g)
def check():
 t=np.arange(240)/30
 results=[]
 for deg in [5,10,15,25,35]:
  for hz in [.25,.5,1.,1.5,2.,2.5,3.]:
   x=deg*np.sin(2*np.pi*hz*t)
   p,g=score_angles(x,x*0).T
   assert np.allclose(score_angles(-x,x*0),np.stack([-p,g],-1),atol=1.e-6)
   results.append([deg,hz,g[40:-40].max(),g[40:-40].mean(),abs(p[40:-40]).max()])
   if deg==25 and .5<=hz<=3:assert .57<g[40:-40].max()<.71
 for a,b in [(0*t,x),(x,x),(t*160,t*160),(t*0+25,t*0),(np.minimum(45,t*35),0*t)]:
  assert score_angles(a,b)[:,1].max()<1e-6
 # Pure translation and leg motion with matching hip/shoulder lines.
 j=np.zeros((240,17,3));j[:,5,0]=.4;j[:,11,0]=.2
 j[:,:,1]+=np.sin(t[:,None]*3);j[:,13:15,2]+=np.cos(t[:,None]*2)
 assert abs(score(j)).max()==0
 a=np.array(results);assert (np.diff(a[:,2].reshape(5,-1),axis=0)>0).all()
 np.savetxt(D/'sweep.csv',a,delimiter=',',header='degrees,hz,peak_sustained,mean_sustained,peak_instant')
 print(a[a[:,0]==25].round(3))
def build():
 check()
 z=[]
 for i in ix:
  with np.load(W/f"semantic_v4/rig/{lab['source_rows'][i]}.npz") as r:
   j=r['j'][int(r['offset']):][:240].astype(float)
  z.append(score(j))
 z=np.array(z,dtype='f')
 assert np.isfinite(z).all() and abs(z).max()<=1.00001
 old=abs(lab['labels'][ix,:,13])
 np.savez(D/'labels.npz',phase=z[:,:,0],strength=z[:,:,1],old=old,ix=ix,ids=ids)
 for sl in [slice(193,None),slice(159,193),slice(159)]:
  a=z[sl,:,1]
  print(len(a),np.round([a.mean(),a.std(),(a>=.35).mean(),(a>=.65).mean(),np.corrcoef(a.ravel(),old[sl].ravel())[0,1]],4),len(np.unique(ids[sl][(a>=.35).any(1)])))
if __name__=='__main__':build()
