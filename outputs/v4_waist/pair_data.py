from restart_labels import *
from collections import defaultdict
sys.path.insert(0,str(H.parent/'factorial_v5'))
from dataset import recipes
P=D/'paired';P.mkdir(exist_ok=True)
F=C/'paired';F.mkdir(exist_ok=True)
def build():
 groups=defaultdict(list)
 z=np.load(D/'labels.npz')
 assert np.array_equal(ix,z['ix'])
 for i,k in enumerate(ix):
  c=recipes[k];groups[c['id'],c['start']].append(i)
 source=np.arange(len(ix))
 for g in groups.values():
  assert np.ptp(z['phase'][g],axis=0).max()<1e-5
  source[g]=g[0]
 y=np.stack([z['strength'],z['phase']],-1)[source]
 assert np.array_equal(y[:53],y[53:106]) and np.array_equal(y[:53],y[106:159])
 rng=np.random.default_rng(614)
 train=np.unique(source[193:])
 sel=np.r_[np.arange(159,193),rng.choice(train,256,replace=False)]
 wear=np.array([rng.choice(sorted(set(['01','03','05','07','08','09'])-{recipes[ix[i]]['wear']})) for i in sel])
 path=P/'data.npz'
 if path.exists():
  old=np.load(path)
  for key,val in dict(y=y,source=source,sel=sel,wear=wear).items():assert np.array_equal(old[key],val)
 else:np.savez(path,y=y,source=source,sel=sel,wear=wear)
 print('pairs',len(sel),'train strong windows',(y[sel[34:],:,0]>=.35).any(1).sum(),flush=True)
def generate():
 from restart_rgb import Renderer,backbone,torch,load_file,time
 from native_gl import motion
 import cv2
 z=np.load(P/'data.npz');ren=Renderer(indoor=False)
 e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(W/'jepa/model.safetensors')),strict=True);e.eval()
 start=time.time()
 with torch.inference_mode():
  for n,(i,w) in enumerate(zip(z['sel'],z['wear'])):
   dest=F/f'{i}_{w}.npy'
   if dest.exists():continue
   c=recipes[ix[i]];b=dict(c,wear=str(w),actual=str(w))
   data=motion(c);rgb=ren.render(b,data=data)
   if n in [0,2,34,41,95,160]:
    orig=ren.render(c);assert np.mean(abs(orig[120].astype(float)-rgb[120]))>0.5
    cv2.imwrite(str(F/f'{n}.jpg'),np.hstack([orig[120],rgb[120]])[:,:,::-1])
   x=torch.as_tensor(rgb,device='cuda').float()/255
   x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2).reshape(12,20,3,384,224).transpose(1,2).contiguous().bfloat16()
   with torch.autocast('cuda',dtype=torch.bfloat16):a=e(x).reshape(60,2,336,768).mean(1).half()
   assert torch.isfinite(a).all()
   np.save(F/'tmp.npy',a.cpu().numpy());(F/'tmp.npy').replace(dest)
   if n%25==0:print(n,time.time()-start,flush=True)
 ren.close()
if __name__=='__main__':build();generate()
