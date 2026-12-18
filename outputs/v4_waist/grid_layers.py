"""Run unmodified grid_probe training serially, holding only one layer in RAM."""
import sys, time, gc, json
from pathlib import Path
import numpy as np, torch
import grid_probe as gp
from dual_cache import reproduce,Renderer,recipes,store,CACHE
from features import backbone
from safetensors.torch import load_file
root=gp.out/'layers'
seeds=[11,23,37]
@torch.inference_mode()
def extract(level,mem):
 enc=backbone()
 enc.blocks[8:].float()
 enc.norms_block[-1].float()
 state=load_file(str(reproduce.W/'jepa/model.safetensors'))
 enc.load_state_dict(state,strict=True)
 assert all(torch.equal(v,state[k].to(v)) for k,v in enc.state_dict().items())
 del state
 enc.eval()
 assert enc.hierarchical_layers==[2,5,8,11]
 ren=Renderer(indoor=False)
 idx=torch.arange(120).reshape(-1,10,6).transpose(1,2).reshape(-1).argsort().cuda()
 start=time.time()
 print('extract',level,'original verified',flush=True)
 class Stop(Exception):pass
 def get(x):
  if level==8:
   z=torch.nn.functional.layer_norm(x.float(),(768,),eps=enc.norms_block[-1].eps)
  else:z=enc.norms_block[enc.hierarchical_layers.index(level-1)](x.float())
  return z.reshape(120,336,768).index_select(0,idx).reshape(60,2,336,768).mean(1).half()
 def hook(m,args,output):
  buf.append(get(output[0]))
  if not check:raise Stop
 buf=[]
 enc.blocks[level-1].register_forward_hook(hook)
 for n,i in enumerate(gp.ix):
  c=recipes[i];assert c['id']==gp.ids[n]
  check=n in (0,159,193,194,350,930)
  prefix=store/f'{i}.pt'
  if level>=8 and prefix.exists() and not check:
   x=torch.load(prefix,map_location='cpu',weights_only=True).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    if level==8:buf.append(get(x))
    else:
     try:enc.blocks[8](x,T=10,H_patches=24,W_patches=14,mode='video')
     except Stop:pass
  else:
   try:pooled=reproduce.features_rgb(enc,ren.render(c))
   except Stop:pass
   if check:
    z=torch.from_numpy(np.load(CACHE/f'grid336_original/{i}.npy')).cuda()
    ref=gp.view(z,84)
    cs=torch.nn.functional.cosine_similarity(ref,pooled.float().reshape_as(ref),dim=-1).mean().item()
    print('check',level,n,cs,flush=True)
    assert cs>.995
  assert len(buf)==1
  v=buf.pop()
  assert torch.isfinite(v).all()
  mem[n].copy_(v)
  if (n+1)%100==0 or n in (0,len(gp.ix)-1):print('loaded',level,n+1,round(time.time()-start,1),flush=True)
 ren.close()
def run(level):
 gp.dest=root/str(level)
 gp.dest.mkdir(exist_ok=True,parents=True)
 pending=[s for s in seeds if not (gp.dest/f'336_{s}.json').exists()]
 if pending:
  a=torch.empty((len(gp.ix),60,336,768),dtype=torch.float16)
  extract(level,a)
  gc.collect();torch.cuda.empty_cache()
  for seed in pending:gp.train(a,336,seed)
  del a
  gc.collect();torch.cuda.empty_cache()
 v=np.mean([np.load(gp.dest/f'336_{s}.npy') for s in seeds],axis=0)
 print('complete',level,gp.metrics(v,gp.y[:159]),flush=True)
if __name__=='__main__':
 level=int(sys.argv[1])
 assert level in [3,6,8,9]
 run(level)
