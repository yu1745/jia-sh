"""Offline video -> 7.5 Hz, 32-dimensional unit vectors. No teacher, pose network or rig required."""
from pure_net import create,packed,torch,np,F,Path
import subprocess,argparse
@torch.inference_mode()
def infer(m,rgb):
 assert rgb.ndim==4 and rgb.shape[1:]==(192,108,3) and len(rgb)>0
 frames=len(rgb);n=(frames+3)//4
 if frames<240 or frames%4:
  rgb=np.pad(rgb,((0,max(240,4*n)-frames),(0,0),(0,0),(0,0)),mode='edge')
 last=max(0,n-60)
 starts=np.unique(np.r_[np.arange(0,last+1,15),last])
 accum=torch.zeros(max(n,60),32,device='cuda')
 w=torch.sin((torch.arange(60,device='cuda')+.5)*torch.pi/60).square()
 for j in range(0,len(starts),4):
  s=starts[j:j+4]
  a=np.stack([packed(rgb[4*i:4*i+240]) for i in s])
  x=torch.from_numpy(a).cuda().float()/127.5-1
  z=F.normalize(m(x),dim=-1)
  for i,q in zip(s,z):accum[i:i+60]+=q*w[:,None]
 out=F.normalize(accum[:n],dim=1).cpu().numpy()
 assert np.isfinite(out).all()
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('video',type=Path);p.add_argument('out',type=Path)
 opt=p.parse_args()
 vf='fps=30,scale=108:192:force_original_aspect_ratio=decrease:flags=area,pad=108:192:(ow-iw)/2:(oh-ih)/2:color=0x808080'
 frames=subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(opt.video),'-vf',vf,'-pix_fmt','rgb24','-f','rawvideo','-'])
 a=np.frombuffer(frames,np.uint8).reshape(-1,192,108,3)
 m=create('long').eval()
 z=infer(m,a)
 np.savez_compressed(opt.out,embedding=z,start_frame=np.arange(len(z))*4,time_s=np.arange(len(z))*4/30,frames=len(a))
 print(len(a),z.shape)
