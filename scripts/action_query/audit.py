from generate import *
import cv2
from collections import Counter
jobs=plan()
for i in range(0,len(jobs),2):
 a,b=jobs[i:i+2]
 assert dict(a,y=b['y'])==b
 axis=b['axis']
 assert list(np.flatnonzero(np.subtract(b['y'],a['y'])))==[axis]
 cols=np.flatnonzero((motion(a)!=motion(b)).any(0))
 assert len(cols) and set(cols)<=set([[14,16],[11],[39,40,66,67],[17,20],[21,24]][axis])
for s in ('train','dev','test','new'):
 rows=[r for r in jobs if r['split']==s]
 print(s,Counter(r['body'] for r in rows),len(set(tuple(np.flatnonzero(r['y'])) for r in rows)))
 assert len(set(tuple(np.flatnonzero(r['y'])) for r in rows))==(16 if s in ('train','dev') else 20)
if __name__=='__main__':
 from restart_rgb import Renderer,recipes
 ren=Renderer(indoor=False)
 rng=np.random.default_rng(77);imgs=[]
 for axis in range(5):
  for i in rng.choice([n for n in range(0,960,2) if jobs[n]['axis']==axis],3,replace=False):
   j=jobs[i]
   c=dict(recipes[1238],distance=3.45,aim=.88,height=.95,offset=0.,fov=41.,black=False,sleeve='0',pants='0',tint=16777215,wear=j['body'],theta=j['theta'])
   x=ren.render(c,data=np.tile(np.vstack([motion(j),motion(jobs[i+1])]),(6,1)))[:40]
   norms=np.abs(x[:20].astype(float)-x[20:]).mean((1,2,3))
   assert norms.max()>.05
   t=np.argmax(norms);v=cv2.resize(np.hstack([x[t],x[t+20]])[:,:,::-1],(280,240))
   cv2.putText(v,f"{names[axis]} +{jobs[i+1]['y'][axis]:.2f}",(4,17),0,.45,(0,0,180),1)
   imgs.append(v)
 cv2.imwrite(str(out/'audit.jpg'),np.vstack([np.hstack(imgs[i:i+3]) for i in range(0,15,3)]))
 ren.close()
