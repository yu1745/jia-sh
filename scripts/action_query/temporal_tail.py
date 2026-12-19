from temporal_data import *
def tail(e,x):
 y=e.blocks[-1](x,mask=None,T=10,H_patches=24,W_patches=14,return_attn=False,mode='video')[0]
 return e.norms_block[-1](y).reshape(-1,10,336,768)
@torch.no_grad()
def cache_tail():
 e=encoder()
 ren=Renderer(indoor=True)
 slot=[]
 hook=e.blocks[-1].register_forward_pre_hook(lambda module,args:slot.append(args[0].detach()))
 for i in [*range(48,56),*range(44,48),*range(24)]:
  path=store/f'last{i}.npz'
  if path.exists():continue
  images,w,f,_=sample(ren,i)
  rgb=images[int(i%4 in (1,2))].reshape(12,20,384,224,3)
  out={}
  for k,a in variants(rgb,i).items():
   if k=='reverse' and i<48:continue
   with torch.autocast('cuda',dtype=torch.bfloat16):
    z=e(prep(a)).reshape(12,10,336,768)
    x=slot.pop()
    if i==48:
     assert torch.allclose(tail(e,x),z)
     slot.clear()
   out[k]=x.half().cpu().numpy()
  np.savez(store/'lasttmp.npz',**out)
  (store/'lasttmp.npz').replace(path)
  print(i,flush=True)
 hook.remove()
 ren.close()
if __name__=='__main__':cache_tail()
