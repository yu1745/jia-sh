from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
p=Path(__file__).resolve().parent
out=p/'strict_kpop'
a,b=[np.load(f/'v4_full.npz')['axes'][:,5] for f in (p.parent/'vision191',out)]
def wrap(x):return (x+180)%360-180
for l,r in [(0,len(a)),(0,120),(330,660),(360,450),(480,570)]:
 for x in (a[l:r],b[l:r]):
  d=abs(wrap(np.diff(x)))
  u=np.unwrap(x,period=360)
  print(l,np.round([d.mean()*30,np.percentile(d,95)*30,*[abs(wrap(x[k:]-x[:-k])).mean() for k in (6,15,30)],abs(u-gaussian_filter1d(u,3)).mean(),x.min(),x.max()],2))
for t in [2,12.8,13,14,16.5,17.57]:
 i=round(t*30);print(t,wrap(a[i]),wrap(b[i]))
for z in [a,b]:
 d=abs(wrap(z[6:]-z[:-6]));print('max',d.max(),d.argmax()/30)
x,y=[abs(wrap(z[6:]-z[:-6])) for z in [a,b]]
v=(y[:5700]-x[:5700]).reshape(-1,30).mean(1)
print('more',sum(v>0),np.argsort(v)[-6:],np.sort(v)[-6:])
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
fig,axs=plt.subplots(3,1,figsize=(12,7),layout='constrained')
for ax,(l,r) in zip(axs,[(0,191),(0,22),(11,19)]):
 for z,n,c in [(a,'原始 V4','#64748b'),(b,'本次重渲染版','#d14a21')]:
  u=wrap(z[l*30:r*30].copy());u[1:][abs(np.diff(u))>180]=np.nan
  ax.plot(np.arange(len(u))/30+l,u,label=n,color=c,lw=1.5)
 ax.set(xlim=(l,r),ylabel='偏航角 (°)');ax.grid(alpha=.22);ax.axhline(0,color='k',alpha=.15)
axs[0].legend(ncol=2);axs[-1].set_xlabel('时间 (秒)')
fig.savefig(out/'yaw.png',dpi=145)
