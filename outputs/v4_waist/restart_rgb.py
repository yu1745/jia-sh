"""Native RGB -> frozen original V-JEPA last layer, full spatial grid; no training."""
from pathlib import Path
import sys,time,torch,numpy as np
import grid_probe as gp
from dual_cache import reproduce,Renderer,recipes,CACHE
from features import backbone
from safetensors.torch import load_file
@torch.inference_mode()
def run():
 enc=backbone()
 enc.blocks[8:].float();enc.norms_block[-1].float()
 enc.load_state_dict(load_file(str(reproduce.W/'jepa/model.safetensors')),strict=True)
 enc.eval()
 ren=Renderer(indoor=False)
 scale='--scale' in sys.argv
 if scale:from restart_scale import compute
 folder=CACHE/'restart'/('zoom_eval' if scale else 'B20');folder.mkdir(exist_ok=True,parents=True)
 mean=torch.tensor([.485,.456,.406],device='cuda')
 std=torch.tensor([.229,.224,.225],device='cuda')
 start=time.time()
 for n,i in enumerate(gp.ix):
  if scale and n>=193:break
  f=folder/f'{i}.npy'
  if f.exists():continue
  c=recipes[i];assert c['id']==gp.ids[n]
  if scale:mult,c=compute(i)
  x=ren.render(c)
  z=((torch.from_numpy(x).cuda().float()/255-mean)/std).permute(0,3,1,2).reshape(12,20,3,384,224).transpose(1,2).contiguous().bfloat16()
  with torch.autocast('cuda',dtype=torch.bfloat16):a=enc(z).reshape(60,2,336,768).mean(1).half()
  assert torch.isfinite(a).all()
  if scale and n in (0,15,32,55,89,145,163,175):
   import cv2
   left=ren.render(recipes[i])
   pair=np.hstack([left[120],x[120]])
   cv2.imwrite(str(folder/f'{n}.jpg'),pair[:,:,::-1])
  if not scale and n in [0,159,193,350,930]:
   ref=gp.view(torch.from_numpy(np.load(CACHE/f'grid336_original/{i}.npy')).cuda(),84)
   result=reproduce.features_rgb(enc,x).reshape_as(ref)
   cs=torch.nn.functional.cosine_similarity(ref,result.float(),dim=-1).mean().item()
   assert cs>.995
   print('matched A input',n,cs,flush=True)
  np.save(folder/'next.npy',a.cpu().numpy());(folder/'next.npy').replace(f)
  if (n+1)%50==0 or n in [0,1262]:print(n+1,round(time.time()-start,1),flush=True)
 ren.close()
if __name__=='__main__':run()
