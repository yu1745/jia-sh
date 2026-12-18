from dual_cache import *
from dataset import vjread
import time
original='--original' in sys.argv
rawdir=CACHE/('grid336_original' if original else 'grid336');rawdir.mkdir(exist_ok=True)
ix=np.r_[test,dev,np.flatnonzero(ok[:1196])]
assert len(ix)==1263 and len(test)==159 and len(dev)==34
@torch.inference_mode()
def run():
 if original:
  from features import backbone
  from safetensors.torch import load_file
  # Same dtypes as reproduce.core(), restore exclusively from the base file.
  enc=backbone()
  enc.blocks[8:].float()
  enc.norms_block[-1].float()
  state=load_file(str(reproduce.W/'jepa/model.safetensors'))
  enc.load_state_dict(state,strict=True)
  assert all(torch.equal(v,state[k].to(v)) for k,v in enc.state_dict().items())
  print('verified original',len(state),'tensors',flush=True)
  del state
  enc.eval()
 else:enc=reproduce.core()
 ren=Renderer(indoor=False)
 idx=torch.arange(120).reshape(-1,10,6).transpose(1,2).reshape(-1).argsort().cuda()
 buf=[]
 def grab(m,args,z):
  buf.append(z.reshape(120,336,768).index_select(0,idx).reshape(60,2,336,768).mean(1).half())
 enc.norms_block[-1].register_forward_hook(grab)
 start=time.time();count=0
 for n,i in enumerate(ix):
  f=rawdir/f'{i}.npy'
  if f.exists():continue
  prefix=store/f'{i}.pt'
  assert recipes[i]['id']==data['ids'][i]
  if prefix.exists():
   x=torch.load(prefix,map_location='cpu',weights_only=True).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    for b in enc.blocks[8:]:x=b(x,T=10,H_patches=24,W_patches=14,mode='video')[0]
    enc.norms_block[-1](x)
  else:
   pooled=reproduce.features_rgb(enc,ren.render(recipes[i]))
  a=buf.pop()
  assert torch.isfinite(a).all()
  if n%32==0 or count<3 or n in (159,193,194,195):
   b=a.float().reshape(60,12,2,7,2,768).mean((2,4)).reshape(60,84,768)
   if not prefix.exists():assert (b-pooled.float()).abs().mean().item()<.002
   c=torch.from_numpy(vjread(i)).cuda().float().reshape_as(b)
   cs=torch.nn.functional.cosine_similarity(b,c,dim=-1).mean().item()
   print(n,i,prefix.exists(),round(cs,5),round(time.time()-start,1),flush=True)
  np.save(rawdir/'writing.npy',a.cpu().numpy());(rawdir/'writing.npy').replace(f);count+=1
 print('done',count,time.time()-start,flush=True)
if __name__=='__main__':run()
