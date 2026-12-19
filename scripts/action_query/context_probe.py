"""Probe full-rate temporal context without changing released predictions."""
from temporal_data import encoder,torch,np,g,model
import subprocess,json,time

@torch.inference_mode()
def main():
 out=g.out.parent/'context'
 out.mkdir(exist_ok=True)
 e=encoder()
 path=g.out.parent/'v2/full2.mp4'
 vf='fps=30,scale=224:384:force_original_aspect_ratio=decrease,pad=224:384:(ow-iw)/2:(oh-ih)/2,fillborders=left=4:right=4:mode=smear'
 frames=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-ss','18','-i',str(path),'-vf',vf,'-frames:v','128','-an','-pix_fmt','rgb24','-f','rawvideo','-']),'u1').reshape(128,384,224,3).copy()
 x=torch.as_tensor(frames,device='cuda').float()/255
 x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(3,0,1,2).unsqueeze(0).bfloat16()
 def encode(a):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=e(a.contiguous()).reshape(1,a.shape[2]//2,336,768)
  return z
 stats={}
 for n in (20,40,64,96,128):
  a=x[:,:,64-n//2:64+n//2]
  mid=n//4
  z=encode(a)
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()
  start=time.perf_counter()
  for _ in range(3):z=encode(a)
  torch.cuda.synchronize()
  ms=1000*(time.perf_counter()-start)/3
  peak=torch.cuda.max_memory_allocated()/2**20
  assert torch.isfinite(z).all()
  b=a.clone()
  if n>20:
   b[:,:,:n//2-10]=a[:,:,n//2-10:n//2-9]
   b[:,:,n//2+10:]=a[:,:,n//2+9:n//2+10]
  assert torch.equal(a[:,:,n//2-10:n//2+10],b[:,:,n//2-10:n//2+10])
  other=encode(b)
  center=slice(mid-5,mid+5)
  change=(z[:,center].float()-other[:,center].float()).norm()/z[:,center].float().norm()
  stats[n]=dict(shape=list(z.shape),ms=round(ms,2),peak_MiB=round(peak),relative_change=float(change))
  print(n,stats[n],flush=True)
  (out/'probe.json').write_text(json.dumps(stats,indent=2))
  del z,other
if __name__=='__main__':main()
