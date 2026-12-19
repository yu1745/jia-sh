from unified_fit import Unified,torch,np,dest,store,time
from unified_data import encoder,encode
from concurrent.futures import ThreadPoolExecutor
from real_clips import KEYS,real_grid
import subprocess
def decode(key):
 path=dest.parent/('v3' if key=='portrait' else 'v2')/f'{key}.mp4'
 # Same preprocessing as the 8s baseline. Decode only every fourth RGB frame at full-grid positions.
 vf='fps=30,split=2[a][b];[a]scale=224:384:force_original_aspect_ratio=increase,crop=224:384,setsar=1,gblur=sigma=14[bg];[b]scale=224:384:force_original_aspect_ratio=decrease,setsar=1[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1'
 return np.frombuffer(subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-filter_complex',vf,'-pix_fmt','rgb24','-an','-f','rawvideo','-']),'u1').reshape(-1,384,224,3)
@torch.inference_mode()
def run(signed=False,roll8=False,spatial=False,keys=KEYS):
 if spatial:
  from roll8_grid import GridRoll,pool as spatial_pool
  roll8=True
 output=dest.parent/'roll8' if roll8 else dest.parent/'signed8' if signed else dest
 results=output/'grid' if spatial else output
 results.mkdir(exist_ok=True)
 torch.set_num_threads(4)
 e=encoder()
 models=[]
 grids=[]
 with ThreadPoolExecutor(1) as pool:
  future=pool.submit(decode,keys[0])
  for idx,key in enumerate(keys):
   rgb=future.result()
   if idx+1<len(keys):future=pool.submit(decode,keys[idx+1])
   n=len(rgb);starts=np.unique(np.r_[np.arange(0,n-239,120),n-240])
   zs=[]
   for start in starts:
    zs.append(encode(e,rgb[start:start+240]).cpu())
   del rgb
   if spatial and not real_grid(key).is_file():
    grid=real_grid(key)
    grid.parent.mkdir(exist_ok=True,parents=True)
    tmp=grid.with_suffix('.partial.npz')
    pooled=torch.cat([spatial_pool(z.cuda()).cpu() for z in zs])
    np.savez(tmp,x=pooled.numpy(),starts=starts,n=n)
    tmp.replace(grid)
    print('grids',key,pooled.shape,flush=True)
   if not models:
    for seed in [11,23,37]:
     file=output/f'net{seed}.pt'
     for _ in range(600):
      if file.exists():break
      time.sleep(1)
     m=Unified(seed);m.load_state_dict(torch.load(file,map_location='cpu',weights_only=True));models.append(m.cuda().eval())
     if spatial:
      g=GridRoll()
      g.load_state_dict(torch.load(output/f'grid{seed}.pt',map_location='cpu',weights_only=True))
      grids.append(g.cuda().eval())
   w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
   total=np.zeros((n,3));den=np.zeros(n)
   for start,z in zip(starts,zs):
    with torch.autocast('cuda',dtype=torch.bfloat16):
     x=z.cuda()[None]
     p=torch.stack([m(x)[0] for m in models]).mean(0).cpu().numpy()
     if spatial:
      a=spatial_pool(x)
      p[:,0]=.5+.5*torch.stack([g(a)[0] for g in grids]).mean(0).cpu().numpy()
    total[start:start+240]+=w[:,None]*p
    den[start:start+240]+=w
   assert den.min()>0
   y=total/den[:,None]
   assert np.isfinite(y).all() and y.min()>=0 and y.max()<=1
   header='seconds,hip_signed,squat,arm' if signed else 'seconds,hip,squat,arm'
   if roll8:
    y[:,0]=(y[:,0]-.5)*50
    header='seconds,roll_deg,squat,arm'
   np.savetxt(results/f'{key}.tmp',np.c_[np.arange(n)/30,y],fmt='%.6f',header=header,comments='',delimiter=',')
   (results/f'{key}.tmp').replace(results/f'{key}.csv')
   print(key,n,y.mean(0).round(3),y[780:1050:30,1].round(2),flush=True)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 for flag in ('signed','roll8','grid'):parser.add_argument('--'+flag,action='store_true')
 parser.add_argument('--clip',choices=KEYS,action='append')
 args=parser.parse_args()
 run(args.signed,args.roll8,args.grid,args.clip or KEYS)
