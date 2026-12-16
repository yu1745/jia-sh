from test_high import *
A=J/'stride';A.mkdir(exist_ok=True)
C=P/'stride';C.mkdir(exist_ok=True)
def order(k):
 assert k in (1,3,6)
 ix=torch.arange(120).reshape(-1,10,k).transpose(1,2).reshape(-1)
 assert torch.equal(ix.sort().values,torch.arange(120))
 assert ((ix.reshape(-1,10).diff(dim=1))==k).all()
 return ix
def features(core,v,a,k):
 idx=order(k).to(a.device)
 return extract(core,v,a,idx,idx.argsort())
def extract(core,v,a,idx,rev):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=(core.patch_embed(a)+core.video_mod_embed).reshape(120,336,768)
  z=z.index_select(0,idx).reshape(12,3360,768)
  for blk in core.blocks:
   z=blk(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
  z=core.norms_block[-1](z).reshape(120,336,768).index_select(0,rev)
  # Match the trained adapter exactly for mean pooling. Also retain all four subcells + the temporal difference.
  x=z.reshape(60,2,12,2,7,2,768)
  avg=v.proj(x.mean((1,3,5)))
  u=v.proj(z).reshape(60,2,12,2,7,2,96)
  sub=u.mean(1).permute(0,1,3,2,4,5).reshape(60,12,7,4,96)
  dt=(u[:,1]-u[:,0]).mean((2,4))
  return torch.cat([avg.unsqueeze(-2),sub,dt.unsqueeze(-2)],dim=-2).half()
def groups():
 d=plan()
 return sum([d[k] for k in ('dev','full','full02','full04','train')],[])
@torch.inference_mode()
def cache():
 core,v,h=restore()
 a=torch.zeros(12,3,20,384,224,dtype=torch.bfloat16,device='cuda')
 idx=order(1).cuda();rev=idx.argsort()
 def go():return extract(core,v,a,idx,rev)
 for _ in range(2):out=go()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=torch.cuda.current_stream()):out=go()
 indexes={k:(order(k).cuda(),order(k).argsort().cuda()) for k in (1,3,6)}
 cs=groups()
 left=[i for i in range(len(cs)) if not (C/f'{i}.npy').exists()]
 if not left:return
 start=time.time()
 def store(i,x):
  a.copy_(prepare(x));buf=[]
  for k,(u,w) in indexes.items():
   idx.copy_(u);rev.copy_(w);g.replay()
   if i==0:
    ref=features(core,v,a,k)
    assert torch.allclose(out,ref,atol=.002)
    if k==1:
     with torch.autocast('cuda',dtype=torch.bfloat16):
      b=v.proj(dense(core,a))
     print('k=1 maxdiff',float((b-out[:,:,:,0]).abs().max()),flush=True)
     assert torch.allclose(b.float(),out[:,:,:,0].float(),atol=.002)
   buf.append(out.clone())
  raw=torch.stack(buf).cpu().numpy()
  assert np.isfinite(raw[:,::10]).all()
  dest=C/f'{left[i]}.npy'
  np.save(C/'part.npy',raw)
  (C/'part.npy').replace(dest)
  if i%50==0 or i in [3,10,236]:print('stored',i+1,len(left),time.time()-start,flush=True)
 print(render([cs[i] for i in left],store),flush=True)
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):cache()

