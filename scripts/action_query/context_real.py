"""Run 8s full-attention Global4 on the exact clips served in the review page."""
from context_fit import Head,torch,np,dest
from context_data import encoder,features,model
import subprocess
@torch.inference_mode()
def run():
 torch.set_num_threads(4)
 e=encoder();q=model(11).eval().cuda()
 heads=[]
 for seed in [11,23,37]:
  m=Head()
  m.load_state_dict(torch.load(dest/f'global4_{seed}.pt',map_location='cpu',weights_only=True))
  heads.append(m.cuda().eval())
 for key in ['korean','real','full2','full1','portrait','red','black']:
  path=dest.parent/('v3' if key=='portrait' else 'v2')/f'{key}.mp4'
  # Preserve the frame and extend it with a blurred copy, never a solid matte.
  vf='fps=30,split=2[a][b];[a]scale=224:384:force_original_aspect_ratio=increase,crop=224:384,setsar=1,gblur=sigma=14[bg];[b]scale=224:384:force_original_aspect_ratio=decrease,setsar=1[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1'
  rgb=np.frombuffer(subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-filter_complex',vf,'-pix_fmt','rgb24','-an','-f','rawvideo','-']),'u1').reshape(-1,384,224,3)
  n=len(rgb);assert n>=240
  starts=np.unique(np.r_[np.arange(0,n-239,120),n-240])
  w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
  total=np.zeros((n,4));den=np.zeros(n)
  for start in starts:
   u=features(e,q,rgb[start:start+240],4,60)
   x=torch.from_numpy(u).cuda()[None]
   p=torch.stack([m(x)[0] for m in heads]).mean(0).cpu().numpy()
   assert p.shape==(60,4)
   for j in range(4):total[start:start+240,j]+=w*np.interp(np.arange(240),np.arange(60)*4+1.5,p[:,j])
   den[start:start+240]+=w
  assert den.min()>0
  y=total/den[:,None]
  assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
  np.savetxt(dest/f'{key}.csv',np.c_[np.arange(n)/30,y],fmt='%.6f',header='seconds,hip,squat,arm,bend',comments='',delimiter=',')
  print(key,n,len(starts),y.mean(0).round(3),flush=True)
if __name__=='__main__':run()
