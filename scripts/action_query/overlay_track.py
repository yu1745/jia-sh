"""Pose is display metadata only, never provided to QueryNet."""
from pathlib import Path
import numpy as np,sys,json,subprocess
from scipy.ndimage import median_filter,gaussian_filter1d
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'outputs/training'))
from rtmpose import detect,ort,cv2,W
opt=ort.SessionOptions();opt.intra_op_num_threads=1
pose=ort.InferenceSession(str(W/'rtm.onnx'),opt,providers=['CPUExecutionProvider'])
cv2.setNumThreads(1)
def track(img):
 h,w=img.shape[:2]
 pts=detect(pose,img)
 shoulders=pts[5:7,:2].mean(0)
 hips=pts[11:13,:2].mean(0)
 length=np.clip(np.linalg.norm(hips-shoulders),.15*h,.52*h)
 head=pts[:5,:2].mean(0)
 if pts[:5,2].mean()<.28 or head[1]>=shoulders[1]:
  head=shoulders+(shoulders-hips)*.44
 side=np.clip(.86*length,.115*w,.37*w)
 return np.array([head[0]/w,(head[1]-.42*length)/h,hips[0]/w,hips[1]/h,shoulders[0]/w,shoulders[1]/h,side/w,length/h])
dest=root/'artifacts/action_query/natural'
dest.mkdir(exist_ok=True,parents=True)
with ThreadPoolExecutor(5) as pool:
 for name in ['red','portrait','real','full1','full2','korean','black']:
  src=dest.parent/('v3' if name=='portrait' else 'v2')/(name+'.mp4')
  path=dest/(name+'.json')
  if path.exists():continue
  wide=name in ('red','black')
  w=456 if wide else 174
  cmd=['ffmpeg','-nostdin','-v','error','-i',str(src),'-vf',f'fps=6,scale={w}:256','-f','rawvideo','-pix_fmt','bgr24','-']
  rows=[]
  with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
   while True:
    buf=proc.stdout.read(3*w*256*60)
    if not buf:break
    rows.extend(pool.map(track,np.frombuffer(buf,np.uint8).reshape(-1,256,w,3)))
   assert proc.wait()==0 and rows
  p=gaussian_filter1d(median_filter(rows,size=(3,1)),.8,axis=0)
  path.write_text(json.dumps(p.round(4).tolist()))
  print(name,len(p),flush=True)
