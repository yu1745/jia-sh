"""Track horizontal velocity at the pelvis and upper torso for temporal verification."""
from action_cache_paths import action_cache
from pathlib import Path
import cv2,numpy as np,json,subprocess
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[2]
base=root/'artifacts/action_query'
cache=action_cache('hip_motion')
cache.mkdir(exist_ok=True,parents=True)
def extract(key):
 src=base/('v3' if key=='portrait' else 'v2')/f'{key}.mp4'
 tr=np.array(json.loads((base/'natural'/f'{key}.json').read_text()))
 w=512 if key in ['black','red'] else 192
 h=288 if w==512 else 330
 cmd=['ffmpeg','-v','error','-threads','2','-i',str(src),'-vf',f'fps=15,scale={w}:{h}','-pix_fmt','gray','-f','rawvideo','-']
 prev=None;rows=[]
 with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
  while True:
   data=p.stdout.read(w*h)
   if not data:break
   im=np.frombuffer(data,'u1').reshape(h,w)
   if prev is not None:
    u=max(0,(len(rows)+.5)*6/15-.5);i=min(int(u),len(tr)-1)
    _,_,x,y,sx,sy,_,l=tr[i]+(u-i)*(tr[min(i+1,len(tr)-1)]-tr[i])
    L=l*h
    groups=[]
    for f in [1.,.22]:
     cx=(sx+(x-sx)*f)*w;cy=np.clip((sy+(y-sy)*f)*h,.12*L,h-1-.12*L)
     gx,gy=np.meshgrid(np.linspace(-.27,.27,11),np.linspace(-.16,.16,7))
     groups.append(np.stack([cx+gx*L,cy+gy*L],-1).reshape(-1,2))
    a=np.concatenate(groups).astype('f')
    b,st,err=cv2.calcOpticalFlowPyrLK(prev,im,a,None,winSize=(13,13),maxLevel=2)
    back,st2,_=cv2.calcOpticalFlowPyrLK(im,prev,b,None,winSize=(13,13),maxLevel=2)
    valid=(st[:,0]>0)&(st2[:,0]>0)&(np.linalg.norm(back-a,axis=1)<1.6)&(err[:,0]<32)
    dx=(b[:,0]-a[:,0])/L
    row=[]
    for m,v in zip(valid.reshape(2,-1),dx.reshape(2,-1)):
     row.extend([float(np.median(v[m])) if m.sum()>=8 else np.nan,m.mean()])
    rows.append(row)
   prev=im
  assert p.wait()==0
 np.save(cache/f'{key}.npy',rows)
 print(key,len(rows),flush=True)
if __name__=='__main__':
 cv2.setNumThreads(1)
 with ThreadPoolExecutor(4) as pool:list(pool.map(extract,['korean','full2','red','portrait','real','full1','black']))
