from pathlib import Path
import numpy as np,json
d=Path(__file__).resolve().parents[2]/'artifacts/action_query/roll8'
a=np.load(d/'test.npz')
y=(a['y'][:,:,0]-.5)*50
v=a['yaw'];c=a['crop']
scores={}
for name,p in [('old',np.load(d/'old.npy')),('query',(a['p'][:,:,0]-.5)*50),('grid',np.load(d/'grid.npy'))]:
 assert p.shape==y.shape and np.isfinite(p).all()
 e=abs(p-y)
 sel=abs(y)>=5
 scores[name]=r={}
 for k,m in [('all',v>=0),('front',v<60),('side',(v>=60)&(v<120)),('back',v>=120),('crop',c),('full',~c),('neutral',abs(y)<=1),('fast',abs(np.gradient(y,axis=1))>=2)]:
  if m.any():r[k]=round(float(e[m].mean()),3)
 r['direction_pct']=round(float((p[sel]*y[sel]>0).mean()*100),2)
 r['gain']=round(float(np.sum(p*y)/np.sum(y*y)),3)
 print(name,r)
(d/'metrics.json').write_text(json.dumps(scores,indent=2))
