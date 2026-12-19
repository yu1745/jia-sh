from roll8_data import torch,np,Renderer,encoder,Tilt,render,store,dest
from roll_view_train import heads,grid
from temporal_data import prep

@torch.inference_mode()
def run():
 ren=Renderer(indoor=True);e=encoder();ms=heads('mix')
 starts=np.arange(0,221,10);rows=[]
 try:
  for i in range(128,144):
   for sign in [1,-1]:
    rgb,y,_=render(ren,900+i,roll=Tilt(i,sign))
    with np.load(store/f'{256+len(rows)}.npz') as a:np.testing.assert_allclose(a['y'],y,atol=.0001)
    p=[]
    for group in np.array_split(starts,5):
     clips=np.stack([rgb[s:s+20] for s in group])
     with torch.autocast('cuda',dtype=torch.bfloat16):
      z=e(prep(clips)).reshape(-1,10,336,768).half()
     x=grid(z)
     p.extend((torch.stack([m(x) for m in ms]).mean(0)*25).flatten().cpu().numpy())
    rows.append(np.interp(np.arange(240),starts+9.5,p))
   print(i,flush=True)
 finally:ren.close()
 np.save(dest/'old.npy',rows)

if __name__=='__main__':run()
