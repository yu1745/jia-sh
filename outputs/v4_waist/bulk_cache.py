from bulk_hip import *
sys.path.insert(0,str(R/'checkpoint'))
import reproduce,torch
@torch.inference_mode()
def run():
 enc=reproduce.core();ren=Renderer(indoor=True)
 start=time.time();done=0
 for i in range(1024):
  dest=root/f'{i}.npy'
  if dest.exists():continue
  c,a,y,m=make(i)
  rgb=ren.render(c,data=a)
  x=reproduce.features_rgb(enc,rgb).cpu()[0].numpy()
  assert x.shape==(60,84,768) and np.isfinite(x).all()
  np.savez(root/f'{i}.npz',y=y,a=a,meta=json.dumps(m))
  np.save(root/'next.npy',x);(root/'next.npy').replace(dest)
  done+=1
  if i%16==15 or i==0:print(i+1,round(time.time()-start,2),round(done/(time.time()-start),3),flush=True)
if __name__=='__main__':run()
