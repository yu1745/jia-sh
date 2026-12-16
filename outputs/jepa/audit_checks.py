from audit_metrics import *
def verify():
 a=dict(np.load(B/'synthetic.npz'));g=a['truth'];rows=[];ci=[]
 def pose(y):
  rad=-np.radians(y);c,s=np.cos(rad),np.sin(rad);one=np.ones_like(rad);z=one*0
  return np.stack([z,z,z,c,z,s,z,one,z,-s,z,c],-1)
 y=np.interp(np.arange(240),[0,30,60,130,160,239],[0,0,360,360,180,180])
 u=events(pose(y))
 assert len(u)==2 and u[0][-1]==1 and u[1][3]==-1
 assert not events(pose(y*0)) and not compare(u,events(pose(-y)))
 assert np.allclose(rot(pose(y),pose(y+360)),0,atol=.001)
 assert axis(np.array([.01,.12,-.12,.12]),np.array([.12,.01,.1,.11]))['correct_pct']==33.33
 assert all(np.isfinite(v).all() for v in a.values())
 for i,id in enumerate(a['ids']):
  gt=g[i];u=events(gt)
  for n in names:
   for j in range(3):
    p=a[n+str(j)][i]
    ev=events(p);hits=compare(u,ev)
    d,q=delta(gt)[:,2],delta(p)[:,2]
    st=abs(d)<=.02;mv=abs(d)>=.08
    rows.append(dict(id=id,model=n,view=j,has=int(bool(u)),counts=int(len(u)==len(ev)),perfect=int(len(u)==len(hits)==len(ev)),matches=len(hits),ng=len(u),npred=len(ev),rounds=sum(e[-1] for e in u),cycles=sum(min(x[-1],y[-1]) for x,y in hits),delay=sum(abs(x[2]-y[2]) for x,y in hits)*1000/30,stationary=st.sum(),false=((sign(q)!=0)&st).sum(),moves=mv.sum(),good=((sign(q)==np.sign(d))&mv).sum(),short=((abs(q)<.08)&mv).sum(),reverse=((sign(q)==-np.sign(d))&mv).sum()))
 write('counts.csv',rows)
 rng=np.random.default_rng(42);idx=rng.integers(65,size=(10000,65))
 for field,base in [('counts','has'),('perfect','has'),('matches','ng'),('cycles','rounds'),('delay','matches'),('false','stationary'),('good','moves'),('short','moves'),('reverse','moves')]:
  data=[]
  for n in names:
   m=np.array([[r[field]*(r['has'] if base=='has' else 1),r[base]] for r in rows if r['model']==n]).reshape(65,3,2).sum(1)
   def score(x):return x[...,0]/np.maximum(x[...,1],1)*(1 if field=='delay' else 100)
   data.append((score(m.sum(0)),score(m[idx].sum(1))))
  v=np.array([t[0] for t in data]);diff=data[1][1]-data[0][1]
  lo,hi=np.quantile(diff,[.025,.975])
  ci.append(dict(metric=field,ResNet=v[0],VJEPA=v[1],delta=v[1]-v[0],low=lo,high=hi))
  print(field,v,lo,hi)
 write('bootstrap.csv',ci)
if __name__=='__main__':verify()
