from predict import *
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import subprocess
sys.path[:0]=[str(H.parent/'motion'),str(H.parent)]
from evaluate import load_net
from motion import ortho
from vmd6 import displacement
@torch.no_grad()
def run(source,m,teacher,head):
 name=source.stem;wide='BV1rRh' in name
 vf=('crop=360:480:246:0,pad=360:640:0:0:color=0x808080,' if wide else '')+'scale=108:192:flags=area,pad=112:192:2:0:color=0x808080'
 frames=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(source),'-vf',vf,'-pix_fmt','rgb24','-f','rawvideo','-'])
 x=np.frombuffer(frames,np.uint8).reshape(-1,192,112,3)
 n=len(x);assert n in (2700,2550,8880)
 starts=np.unique(np.r_[np.arange(0,n-99,12),n-100])
 weight=np.sin((np.arange(100)+.5)*np.pi/100)**2+.002
 total=np.zeros(n);totalv=np.zeros(n);rot=np.zeros((n,3,3));vel=np.zeros((n,3))
 uv=np.zeros((n,17,2));pose=np.zeros((n,17,3))
 for j in range(0,len(starts),8):
  ii=starts[j:j+8]
  a=torch.from_numpy(np.stack([x[q:q+100] for q in ii])).cuda().reshape(len(ii),25,4,192,112,3).permute(0,1,3,4,2,5).reshape(len(ii),25,192,112,12)
  tokens,v,hm=four_views(m,a.float()/127.5-1,teacher,'mirror')
  z,tr=unpack(tokens,v,teacher)
  h=(hm.softmax(-1)@m.grid).reshape(len(ii),25,34)
  h=F.interpolate(h.transpose(1,2),size=100,mode='linear',align_corners=False).transpose(1,2).reshape(len(ii),100,17,2).cpu().numpy()
  zz=z.cpu().numpy()
  obs=(torch.cat([z,z[:,-1:].expand(-1,20,-1,-1)],1).flatten(2),F.pad(v.reshape(len(ii),100,3),(0,0,0,20)),torch.zeros(len(ii),120,dtype=torch.bool,device='cuda'))
  p,r=head(*obs)
  dp=np.diff(p[:,:100].cpu().numpy(),axis=1)
  r=ortho(r[:,:100]).cpu().numpy()
  for k,q in enumerate(ii):
   uv[q:q+100]+=weight[:,None,None]*h[k]
   pose[q:q+100]+=weight[:,None,None]*zz[k]
   rot[q:q+100]+=weight[:,None,None]*r[k];total[q:q+100]+=weight
   vel[q+1:q+100]+=weight[1:,None]*dp[k];totalv[q+1:q+100]+=weight[1:]
 vel[1:]/=totalv[1:,None]
 pos=np.cumsum(vel,axis=0)
 pos=gaussian_filter1d(pos,1.8,axis=0)
 pos-=pos[0].copy()
 pos=pos[:,[2,0,1]]*[-1,1,1]
 mat=gaussian_filter1d(rot/total[:,None,None],1.65,axis=0)
 u,_,vt=np.linalg.svd(mat)
 u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
 r=u@vt
 angles=np.stack([np.arctan2(r[:,1,0],r[:,1,1]),np.arcsin(r[:,1,2].clip(-1,1)),-np.arctan2(r[:,0,2],r[:,2,2])],1)
 angles=np.rad2deg(np.unwrap(angles,axis=0))
 norm=displacement(pos)['position_return']
 result=np.c_[np.arange(n),np.arange(n)/30,norm,angles,pos]
 assert np.isfinite(result).all()

 uv/=total[:,None,None];pose/=total[:,None,None]
 if variant=='best':
  prev=np.loadtxt(H/(name+'.csv'),delimiter=',',skiprows=1)
  print('yaw check',np.max(abs((result[:,7]-prev[:,7]+180)%360-180)))
 np.savez(P/(name+'_'+variant+'.npz'),uv=uv,pose=pose,result=result,sv=np.linalg.svd(mat,compute_uv=False))
 turns=np.abs(np.diff(angles[:,2]))
 print(variant,name,'max yaw speed/frame',turns.max(),turns.argmax()/30,'over 30',sum(turns>30),flush=True)
if __name__=='__main__':
 torch.set_num_threads(3)
 teacher=teacher_init();head=load_net('gap_transformer')
 for variant in sys.argv[1:]:
  m=restore(H/(variant+'.pt')).eval()
  for source in sorted(H.parent.glob('BV*.mp4')):run(source,m,teacher,head)
  del m
