from action_cache_paths import action_cache
from knee_features import model,seeds
from natural import Renderer,sample,g,torch,np,backbone,load_file,cache
dest=g.out.parent/'temporal'
store=action_cache('temporal_scene')
for path in [dest,store]:path.mkdir(exist_ok=True)
def encoder():
 e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(g.root/'work/jepa/model.safetensors')),strict=True)
 return e.eval()
def prep(rgb):
 x=torch.as_tensor(rgb,device='cuda').float().reshape(-1,20,384,224,3)/255
 return ((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
def variants(rgb,i):
 a=rgb.reshape(12,20,384,224,3)
 r=np.random.default_rng(i+654)
 return dict(normal=a,still=a[:,[10]*20],shuffle=np.stack([r.permutation(v) for v in a]),reverse=a[:,::-1].copy(),sparse=a[:,np.repeat(np.round(np.linspace(0,19,10)).astype(int),2)])
@torch.inference_mode()
def run():
 ren=Renderer(indoor=True);e=encoder()
 ms=[model(s).cuda() for s in seeds]
 for i in range(48,56):
  path=store/f'{i}.npz'
  if path.exists():continue
  images,w,f,_=sample(ren,i)
  assert np.allclose(f,np.load(cache/f'{i}.npz')['f'])
  data={}
  for view,rgb in enumerate(images):
   modes=variants(rgb,i)
   for name,a in modes.items():
    with torch.autocast('cuda',dtype=torch.bfloat16):
     z=e(prep(a)).reshape(12,10,336,768).half()
     p=torch.stack([m(z) for m in ms]).mean(0)
    data[f'{name}{view}']=p.cpu().numpy()
  np.savez(store/'tmp.npz',**data)
  (store/'tmp.npz').replace(path)
  print(i,flush=True)
  if i==55:
   for name in modes:
    p=np.concatenate([np.load(store/f'{j}.npz')[f'{name}{v}'] for j in range(48,56) for v in range(2)]).reshape(-1,12,4)
    print(name,p[:,1:6:2,0].mean(),p[:,0:6:2,0].mean(),p[:,7,1].mean(),flush=True)
 ren.close()
if __name__=='__main__':run()
