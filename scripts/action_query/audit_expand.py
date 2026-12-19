from expand import *
from generate import motion
from restart_rgb import Renderer,recipes
import cv2
jobs=plan()
rng=np.random.default_rng(1284)
ren=Renderer(indoor=False)
pics=[]
for axis in range(5):
 for lo,hi in [(base,train_end),(dev_end,dev_end+half),(dev_end+half,len(jobs))]:
  i=rng.choice([n for n in range(lo,hi,2) if jobs[n]['axis']==axis])
  c=jobs[i]
  recipe=dict(recipes[1238],aim=.88,fov=41.,tint=16777215,wear=c['body'],theta=c['theta'],**c['style'])
  data=np.tile(np.vstack([motion(jobs[i]),motion(jobs[i+1])]),(6,1))
  rgb=ren.render(recipe,data=data)
  delta=np.abs(rgb[:20].astype(float)-rgb[20:40]).mean((1,2,3))
  assert delta.max()>.05
  t=delta.argmax()
  pair=cv2.resize(np.hstack([rgb[t],rgb[t+20]])[:,:,::-1],(280,240))
  cv2.putText(pair,f"{g.names[axis]} {c['body']} +{jobs[i+1]['y'][axis]:.2f}",(4,17),0,.45,(0,0,180),1)
  pics.append(pair)
ren.close()
cv2.imwrite(str(out/'audit.jpg'),np.vstack([np.hstack(pics[i:i+3]) for i in range(0,15,3)]))
