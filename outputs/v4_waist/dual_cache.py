from waist import *
from predict import convert
from pathlib import Path
import sys
sys.path[:0]=[str(HERE.parents[1]/'checkpoint'),str(HERE.parent/'factorial_v5'),str(HERE.parent/'temporal_v5/native')]
import reproduce
from dataset import recipes
from native_gl import Renderer
store=CACHE/'dual';store.mkdir(exist_ok=True)
dest=HERE/'dual';dest.mkdir(exist_ok=True)
data=np.load(P/'labels.npz')
q=np.loadtxt(HERE/'quarantine.csv',delimiter=',')
ok=(q[:,2]==0)&(q[:,3]<10)
rng=np.random.default_rng(814)
tr=rng.choice(np.flatnonzero(ok[:1196]),96,replace=False)
dev=np.flatnonzero(ok[1196:1238])+1196
test=np.flatnonzero(ok[1238:])+1238
class StopPrefix(Exception):pass
@torch.no_grad()
def cacheone(enc,rgb,i):
 def grab(m,args,output):
  torch.save(output[0].detach().bfloat16().cpu().contiguous().clone(),store/f'{i}.tmp')
  raise StopPrefix
 h=enc.blocks[7].register_forward_hook(grab)
 try:reproduce.features_rgb(enc,rgb)
 except StopPrefix: (store/f'{i}.tmp').replace(store/f'{i}.pt')
 finally:h.remove()
if __name__=='__main__':
 ren=Renderer(indoor=False);enc=reproduce.core()
 for n,i in enumerate(np.r_[tr,dev,test]):
  if (store/f'{i}.pt').exists():continue
  cacheone(enc,ren.render(recipes[i]),i)
  if n%10==0:print(n,i,flush=True)
