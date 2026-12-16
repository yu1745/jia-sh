from orient_rgb import *
from pathlib import Path
import subprocess
from scipy.ndimage import gaussian_filter1d
R=O/'real_C';R.mkdir(exist_ok=True)
root=O.parents[1]
def paths():return sorted(root.glob('BV*.mp4'))
def fuse(pred,starts,n):
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 total=np.zeros(n);rot=np.zeros((n,3,3))
 for p,i in zip(pred,starts):
  total[i:i+240]+=w;rot[i:i+240]+=p*w[:,None,None]
 assert np.all(total>0)
 avg=gaussian_filter1d(rot/total[:,None,None],1.65,axis=0)
 u,s,vt=np.linalg.svd(avg)
 u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
 r=u@vt
 assert np.max(abs(np.linalg.det(r)-1))<1e-5
 return r,s
@torch.inference_mode()
def run():
 files=paths();assert len(files)==3
 from test_high import restore
 core,_,_=restore()
 seed=seeds[np.argmin(json.loads((O/'selection.json').read_text())['scores']['C']['individual'])]
 print('C',seed,flush=True)
 m=load('C',seed)
 for src,n in zip(files,[2700,2550,8880]):
  name=src.stem;wide='BV1rRh' in name
  starts=np.unique(np.r_[np.arange(0,n-239,12),n-240])
  dest=R/(name+'.npz')
  if dest.exists():continue
  vf=('crop=360:480:246:0,pad=360:640:0:0:color=0x808080,' if wide else '')+'scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
  pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(src),'-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
  pred=[];prev=-240;t=time.time()
  x=np.empty((240,384,224,3),np.uint8)
  for j,i in enumerate(starts):
   k=i-prev;prev=i
   if k<240:x[:-k]=x[k:]
   x[-k:]=np.frombuffer(pipe.stdout.read(k*x[0].nbytes),np.uint8).reshape(k,384,224,3)
   pred.append(infer_clip((core,m),x))
   if j%50==0:print(name,j+1,len(starts),round(time.time()-t,1),flush=True)
  assert pipe.stdout.read()==b'' and pipe.wait()==0
  r,s=fuse(pred,starts,n)
  a=angles(r);continuous=np.unwrap(a,period=360,axis=0)
  assert np.isfinite(continuous).all()
  np.savetxt(R/(name+'.csv'),np.c_[np.arange(n),np.arange(n)/30,a,continuous],delimiter=',',header='frame,time_s,roll_deg,pitch_deg,yaw_deg,roll_unwrapped,pitch_unwrapped,yaw_unwrapped',comments='',fmt='%.6f')
  np.savez(dest,r=r,s=s,raw=np.stack(pred),starts=starts,seed=seed,angles=a,cont=continuous)
  print('done',name,n,round(time.time()-t,1),flush=True)
if __name__=='__main__':run()
