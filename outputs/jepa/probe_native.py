from follow_cache import *
U=P/'probe';U.mkdir(exist_ok=True)
L=J/'probe';L.mkdir(exist_ok=True)
def bank(n,part,d):
 return np.lib.format.open_memmap(U/f'{n}_{part}.npy',mode='w+',dtype='f2',shape=(2001,60,d))
@torch.inference_mode()
def native():
 core,v,_=restore()
 # The exact representation immediately before the first learned adapter projection.
 idx=order(6).cuda();rev=idx.argsort()
 def pool(x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=(core.patch_embed(x)+core.video_mod_embed).reshape(120,336,768)
   z=z.index_select(0,idx).reshape(12,3360,768)
   for blk in core.blocks:z=blk(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
   z=core.norms_block[-1](z).reshape(120,336,768).index_select(0,rev)
   return z.reshape(60,2,12,2,7,2,768).mean((1,3,5)).half()
 a=torch.zeros(12,3,20,384,224,dtype=torch.bfloat16,device='cuda')
 for _ in range(2):out=pool(a)
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=torch.cuda.current_stream()):out=pool(a)
 import inspect,high
 sc=vars(high).copy()
 exec(inspect.getsource(high.render).replace("seed=9800000+i","seed=c['seed0']"),sc)
 jobs=groups();left=[i for i in range(len(jobs)) if not (U/f'vj{i}.npy').exists()]
 start=time.time()
 def store(i,x):
  j=left[i];a.copy_(prepare(x));g.replay()
  if i%50==0 or i<3:
   ref=arrays([j],6)[0,...,0,:].float().cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):test=v.proj(out.bfloat16()).float()
   cos=F.cosine_similarity(test,ref,dim=-1).mean().item()
   print('native',i+1,len(left),round(time.time()-start,1),cos,flush=True)
   assert cos>.995
  np.save(U/'tmp.npy',out.cpu().numpy());(U/'tmp.npy').replace(U/f'vj{j}.npy')
 if left:print(sc['render']([dict(jobs[i],seed0=9800000+i) for i in left],store))
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):native()
