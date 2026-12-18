from restart_labels import *
sys.path[:0]=[str(H.parent/'factorial_v5'),str(H.parent/'temporal_v5/native')]
from dataset import recipes
from native_gl import Renderer
import cv2 as cv,subprocess
a=np.load(D/'labels.npz')
y=a['strength'];p=a['phase'];h=a['old'];rng=np.random.default_rng(945)
# Eight randomized strong cases, four old-high/new-low and four controls.
use=np.arange(193,len(ix))
samples=[]
for kind,m,n in [('strong',y>=.47,8),('short',(h>=.4)&(y<.24),4),('low',(h<.1)&(y<.12),4)]:
 rows=use[m[use,25:-25].any(1)]
 for i in rng.choice(rows,n,replace=False):
  f=int(rng.choice(np.flatnonzero(m[i,25:-25])+25))
  samples.append([kind,int(i),int(ix[i]),int(ids[i]),f])
(D/'review.json').write_text(json.dumps(samples))
ren=Renderer(indoor=False)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','448x876','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(D/'review.mp4')],stdin=subprocess.PIPE)
pics=[]
for num,(kind,i,j,k,f) in enumerate(samples):
 x=ren.render(recipes[j])
 seq=np.hstack([x[t] for t in (f-7,f,f+7)])
 row=np.zeros((416,672,3),'uint8');row[32:]=seq
 cv.putText(row,f'{num+1} {kind}  {k}   v4 {h[i,f]:.2f}   amp {y[i,f]:.2f}    signed {p[i,f]:+.2f}',(8,22),0,.56,(220,244,251),1,cv.LINE_AA)
 pics.append(cv.resize(row,(504,312),interpolation=cv.INTER_AREA))
 start=int(np.clip(f-45,0,150))
 for t in range(start,start+90):
  frame=np.zeros((876,448,3),'uint8');frame[:768]=cv.resize(x[t],(448,768))
  cv.putText(frame,f'{num+1:02}   VMD {k}   frame {t}',(9,30),0,.62,(20,20,20),2,cv.LINE_AA)
  for n,(name,z,col) in enumerate([('V4',h[i,t],(165,183,203)),('Amp',y[i,t],(56,213,181)),('Signed',p[i,t],(251,170,89))]):
   y0=778+n*34;cv.putText(frame,f'{name} {z:+.2f}',(6,y0+16),0,.52,col,1,cv.LINE_AA)
   base=145 if n<2 else 290;scale=282 if n<2 else 141
   cv.rectangle(frame,(base,y0),(int(base+z*scale),y0+17),col,-1)
   if n<2:cv.line(frame,(244,y0-2),(244,y0+20),(255,255,255))
  proc.stdin.write(frame.tobytes())
proc.stdin.close();assert proc.wait()==0
for n in range(2):
 g=pics[n*8:(n+1)*8]
 cv.imwrite(str(D/f'review{n}.jpg'),np.vstack([np.hstack(g[i:i+2]) for i in range(0,len(g),2)])[:,:,::-1])
