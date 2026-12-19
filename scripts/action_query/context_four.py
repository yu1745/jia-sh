from context_data import encoder,model,Renderer,torch,store,render,features,time,np
@torch.inference_mode()
def run():
 e=encoder();q=model(11).eval().cuda();ren=Renderer(indoor=True)
 try:
  for i in range(72):
   path=store/f'four{i}.npz'
   if path.exists():continue
   rgb,y,p=render(ren,i)
   with np.load(store/f'{i}.npz') as prev:assert np.allclose(prev['y'],y) and np.array_equal(prev['period'],p)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
   z=features(e,q,rgb,4,60)
   ms=(time.perf_counter()-start)*1000
   np.savez(store/'tmp4.npz',z=z,global4_ms=ms,global4_mem=torch.cuda.max_memory_allocated()/2**20)
   (store/'tmp4.npz').replace(path)
   if i%12==0:print(i,ms,flush=True)
 finally:ren.close()
if __name__=='__main__':run()
