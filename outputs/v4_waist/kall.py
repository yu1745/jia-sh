from score_waist import *
from native_gl import Renderer
import cv2 as cv
cs=json.loads((H/'kpop_plan.json').read_text())
ren=Renderer()
z=np.load(P/'kpop.npz')['y']
out=[]
for i,c in enumerate(cs):
 rgb=ren.render(c);np.save(P/f'krgb{i}.npy',rgb)
 t=abs(z[i,:,40:44]).max(1).argmax()
 strip=cv.resize(np.hstack([rgb[u] for u in (max(0,t-12),t,min(239,t+12))]),(252,144))
 cv.putText(strip,str(i),(3,21),0,.65,(255,50,5),2)
 out.append(strip)
cv.imwrite(str(H/'kall.jpg'),np.vstack([np.hstack(out[i:i+3]) for i in range(0,len(cs),3)])[:,:,::-1])
