from action_cache_paths import action_cache
from roll_view_loss import folder,grid,cache,ncache,np,torch
from roll_data import sample,Renderer,backbone,load_file,g,cv2
from natural import sample as stand
store=action_cache('roll_views')
store.mkdir(exist_ok=True)
@torch.inference_mode()
def run():
 ren=Renderer(indoor=True)
 e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(g.root/'work/jepa/model.safetensors')),strict=True);e.eval()
 pics=[]
 for i in [*range(48,64),*range(112,120),*range(48),*range(64,112)]:
  path=store/f'{i}.npz'
  if path.exists():continue
  if i<64:
   rgb,y,roll=sample(ren,i)
   with np.load(cache/f'{i}.npz') as prev:assert np.allclose(prev['roll'],roll)
  else:rgb=stand(ren,i-64)[0][0]
  test=48<=i<64 or i>=112
  bottom=231 if test else int(np.random.default_rng(i+89).integers(212,269))
  w=round((bottom-30)*224/384)
  zoom=np.stack([cv2.resize(t[30:bottom,112-w//2:112-w//2+w],(224,384)) for t in rgb])
  mask=rgb.copy();mask[:,bottom:]=128
  views=[mask,zoom] if test else [zoom]
  if i in (48,54,60,114):
   pics.append(np.hstack([cv2.resize(t[10],(132,226)) for t in [rgb,mask,zoom]])[:,:,::-1])
   cv2.imwrite(str(folder/'framing.jpg'),np.vstack(pics))
  zs=[]
  for frames in views:
   x=torch.tensor(frames,device='cuda').float().reshape(12,20,384,224,3)/255
   x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
   with torch.autocast('cuda',dtype=torch.bfloat16):z=e(x).reshape(12,10,336,768).half()
   zs.append(grid(z).half().cpu().numpy())
  np.savez(store/'part.npz',z=np.stack(zs),bottom=bottom)
  (store/'part.npz').replace(path)
  if i%5==0:print(i,flush=True)
 ren.close()
if __name__=='__main__':run()
