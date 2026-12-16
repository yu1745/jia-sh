from decoder import Decoder,H,O,P,torch,np,ortho,json,sys,F
sys.path[:0]=[str(O/'distill'),str(O/'pure'),str(O)]
from distill import student,encode
from pure_net import create
from scipy.ndimage import gaussian_filter1d
from vmd6 import displacement
import subprocess
def project(pos,mat):
 pos=gaussian_filter1d(pos,1.8,axis=0)
 pos-=pos[0].copy()
 pos=pos[:,[2,0,1]]*[-1,1,1]
 mat=gaussian_filter1d(mat,1.65,axis=0)
 u,_,vt=np.linalg.svd(mat)
 u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
 r=u@vt
 angles=np.stack([np.arctan2(r[:,1,0],r[:,1,1]),np.arcsin(r[:,1,2].clip(-1,1)),-np.arctan2(r[:,0,2],r[:,2,2])],1)
 angles=np.rad2deg(np.unwrap(angles,axis=0))
 norm=displacement(pos)['position_return']
 n=len(pos)
 return np.c_[np.arange(n),np.arange(n)/30,norm,angles,pos]
def infer(m,head,x,memo):
 n=len(x);starts=np.unique(np.r_[np.arange(0,n-239,12),n-240])
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 rot=np.zeros((n,3,3));v=np.zeros((n,3));tot=np.zeros(n);cnt=np.zeros(n)
 for i in range(0,len(starts),4):
  s=starts[i:i+4]
  a=torch.from_numpy(np.stack([x[k:k+240] for k in s])).cuda().view(len(s),60,4,192,112,3).permute(0,1,3,4,2,5).reshape(len(s),60,192,112,12)
  p,r=head(memo(m,a))
  r=ortho(r).cpu().numpy()
  dv=p.diff(dim=1).cpu().numpy()
  for j,k in enumerate(s):
   rot[k:k+240]+=r[j]*w[:,None,None];tot[k:k+240]+=w
   v[k+1:k+240]+=dv[j]*w[1:,None];cnt[k+1:k+240]+=w[1:]
 v[1:]/=cnt[1:,None]
 return project(v.cumsum(0),rot/tot[:,None,None])
@torch.no_grad()
def main():
 global H
 from joint_train import head,D
 H=D/'real'
 models=[head(tag).eval() for tag in ['large','joint/mix','joint/e2e']]
 old=create('long').eval()
 new=create('long').eval()
 new.load_state_dict(torch.load(D/'e2e/encoder.pt',weights_only=True,map_location='cpu')['state'])
 summary={}
 for src in sorted(O.glob('BV*.mp4')):
  name=src.stem;wide='BV1rRh' in name
  vf=('crop=360:480:246:0,pad=360:640:0:0:color=0x808080,' if wide else '')+'scale=108:192:flags=area,pad=112:192:2:0:color=0x808080'
  frames=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(src),'-vf',vf,'-pix_fmt','rgb24','-f','rawvideo','-'])
  x=np.frombuffer(frames,np.uint8).reshape(-1,192,112,3)
  summary[name]={}
  cache=[]
  def memo(model,a):
   if model is None:return cache.pop(0)
   z=encode(model,a)
   if model is old:cache.append(z)
   return z
  for tag,model,dec in zip(['large','mix','joint'],[old,None,new],models):
   label=tag
   r=infer(model,dec,x,memo)
   print(name,tag,'yaw turn',r[1683,7]-r[1635,7],flush=True)
   assert np.isfinite(r).all() and abs(r[:,2:5]).max()<1.001
   np.savetxt(H/f'{name}_{label}.csv',r,delimiter=',',header='frame,time_s,x_return,y_return,z_return,roll_deg,pitch_deg,yaw_deg,x_m,y_m,z_m',fmt='%.7f',comments='')
   dy=np.abs(np.diff(r[:,7]))
   stats=dict(frames=len(x),peak_yaw_delta=float(dy.max()),peak_time=float(dy.argmax()/30),over30=int((dy>30).sum()),range_m=np.ptp(r[:,8:],axis=0).tolist())
   summary[name][label]=stats;print(name,label,stats,flush=True)
 (H/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
