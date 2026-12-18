from score_waist import *
from native_gl import Renderer
import cv2 as cv,subprocess
rows=json.loads((H/'review.json').read_text())
ren=Renderer(indoor=False)
out=[]
for k,i,f,y,z in rows:
 c=recipes[i].copy()
 a=motion(c)
 rgb=ren.render(c,data=a)
 t=a[:,10:13].copy();t[:,1]=0
 for u in (10,53,80):a[:,u:u+3]-=t
 A=Rotation.from_quat(a[f,13:17]*[-1,-1,1,1]).as_matrix()
 c.update(theta=float(np.arctan2(-A[2,0],A[0,0])+np.pi/2),distance=2.65,aim=.95,height=.95,offset=0.,fov=42.)
 side=ren.render(c,data=a)
 idx=np.arange(max(0,min(f-22,195)),max(0,min(f-22,195))+45)
 np.savez(P/f'r{i}.npz',rgb=rgb[idx],side=side[idx],idx=idx)
 out.append(np.hstack([rgb[f],side[max(0,f-10)],side[f],side[min(239,f+10)]]))
for j in range(0,len(rows),4):
 img=cv.resize(np.vstack(out[j:j+4]),(560,960),interpolation=cv.INTER_AREA)
 cv.imwrite(str(H/f'review{j//4}.jpg'),img[:,:,::-1])
