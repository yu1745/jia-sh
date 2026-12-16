from pathlib import Path
import numpy as np,csv,json
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
B=Path(__file__).resolve().parent/'audit'
W=B.parents[2]/'work'
names=['resnet','k6_space']
def write(file,rows):
 with (B/file).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rot(a,b):
 return np.degrees(np.arccos(np.clip(((a[...,3:]*b[...,3:]).sum(-1)-1)/2,-1,1)))
def yaw(a):
 return np.rad2deg(np.unwrap(-np.arctan2(a[...,5],a[...,11]),axis=-1))
def events(a,threshold=120):
 # Project forward axis onto the ground. Ignore almost vertical samples.
 ok=np.flatnonzero(np.hypot(a[:,5],a[:,11])>=.25)
 if len(ok)<2:return []
 y=smooth(np.interp(np.arange(len(a)),ok,yaw(a[ok])),2.5)
 ii=np.unique(np.r_[0,find_peaks(y,prominence=70)[0],find_peaks(-y,prominence=70)[0],len(y)-1])
 # Split a long arc at sustained pauses, so two turns separated by rest are distinct.
 edges=np.flatnonzero(np.diff(np.r_[False,abs(np.gradient(y))*30<45,False].astype(int)))
 gaps=[(i+j)//2 for i,j in edges.reshape(-1,2) if j-i>=18]
 ii=np.unique(np.r_[ii,np.array(gaps,dtype=int)])
 ev=[]
 for i,j in zip(ii,ii[1:]):
  d=y[j]-y[i]
  if abs(d)<threshold:continue
  t=[int(i+np.argmax((y[i:j+1]-y[i])/d>=p)) for p in [.1,.5,.9]]
  ev.append((*t,int(np.sign(d)),float(d),int((abs(d)+60)//360)))
 return ev
def compare(g,p):
 hit=[]
 if len(g)*len(p):
  cost=np.array([[abs(a[1]-b[1]) if a[3]==b[3] and abs(a[1]-b[1])<=15 else 1e5 for b in p] for a in g])
  i,j=linear_sum_assignment(cost)
  hit=[(g[u],p[v]) for u,v in zip(i,j) if cost[u,v]<1e5]
 return hit
def delta(x):
 # two 0.2s means, 0.5s apart
 v=np.stack([x[...,i:i+6,:3].mean(-2) for i in range(0,x.shape[-2]-5,15)],axis=-2)
 return np.diff(v,axis=-2)
def sign(x,t=.08):
 return np.sign(x)*(np.abs(x)>=t)
def pct(x):return round(float(np.mean(x)*100),2) if np.size(x) else None
def axis(g,p,t=.08):
 st=abs(g)<=.02;mv=abs(g)>=t
 a=sign(p,t)
 return dict(quiet=int(st.sum()),moves=int(mv.sum()),false_pct=pct(a[st]!=0),correct_pct=pct(a[mv]==np.sign(g[mv])),reverse_pct=pct(a[mv]==-np.sign(g[mv])),miss_pct=pct(a[mv]==0))
def synth():
 a=dict(np.load(B/'synthetic.npz'));ids=a['ids']
 gt=a['truth'];rows=[];cases=[];turns=[];mt=[]
 ref=list(csv.DictReader((B.parent/'stride/details.csv').open()))
 for name in names:
  pred=np.stack([a[name+str(j)] for j in range(3)])
  g=np.broadcast_to(gt,pred.shape)
  err=rot(g,pred)
  prev=np.array([float(r['rotation_deg']) for r in ref if r['name']==name and r['domain']=='video'])
  print(name,'vs prior max',abs(err.mean((0,2))-prev).max())
  assert abs(err.mean((0,2))-prev).max()<.05
  for i,id in enumerate(ids):
   for j in range(3):
    y,z=g[j,i],pred[j,i];e=err[j,i]
    k=e.argmax();dy=(yaw(z)-yaw(y)+180)%360-180
    cases.append(dict(model=name,id=id,view=['orig','02','04'][j],rot=e.mean(),over90=pct(e>90),worst_s=k/30,max_deg=e[k],yaw90=pct(abs(dy)>90),depth_mm=abs(y[:,2]-z[:,2]).mean()*1000))
  for t in (90,120,150):
   counts=[];delays=[];pairs=0;ng=nq=0;rounds=[];nrot=prot=rhit=0
   for i,id in enumerate(ids):
    u=events(gt[i],t)
    for j in range(3):
     v=events(pred[j,i],t);h=compare(u,v);ng+=len(u);nq+=len(v);pairs+=len(h)
     delays.extend([(b[2]-a[2])/30 for a,b in h])
     counts.append(len(u)==len(v));nrot+=sum(x[-1] for x in u);prot+=sum(x[-1] for x in v);rhit+=sum(min(x[-1],y[-1]) for x,y in h)
     if t==120:turns.append(dict(model=name,id=id,view=j,truth=json.dumps(u),pred=json.dumps(v),matched=len(h)))
   row=dict(model=name,threshold=t,true=ng,pred=nq,matched=pairs,recall=pct([1]*pairs+[0]*(ng-pairs)),precision=pct([1]*pairs+[0]*(nq-pairs)),count_pct=pct(counts),abs_end_ms=round(np.mean(np.abs(delays))*1000),bias_ms=round(np.mean(delays)*1000),cycles=nrot,cycles_pred=prot,cycles_hit=rhit)
   print(row);mt.append(row)
  for t in (.05,.08,.12):
   for j,key in enumerate(['lateral','vertical','depth']):
    u=g[...,j];v=pred[...,j]
    norm=lambda x:x/np.maximum(np.abs(x).max(-1,keepdims=True),.01)
    row=dict(model=name,axis=key,threshold=t,**axis(delta(g)[...,j],delta(pred)[...,j],t),peak_mae=abs(norm(u)-norm(v)).mean(),fixed_mae=abs(u-v).mean()/1.7,mm=abs(u-v).mean()*1000,zero_mm=abs(u).mean()*1000,beats_zero=int((abs(u-v).mean((0,2))<abs(u).mean((0,2))).sum()))
    rows.append(row)
    if t==.08:print(row)
 write('axes.csv',rows);write('cases.csv',cases);write('events.csv',turns);write('turns.csv',mt)
if __name__=='__main__':synth()

