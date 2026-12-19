from action_cache_paths import action_cache
from generate import motion,root,out,np,json,sys,Rotation
from restart_rgb import Renderer,recipes,backbone,load_file
import cv2,torch
dest=out.parent/'v3'
store=action_cache('extra4_scene')
for p in (dest,store):p.mkdir(exist_ok=True,parents=True)
def block(i):
 r=np.random.default_rng(8150+i)
 body=(['01','03','05','07','08','09'][i%6] if i<48 else ['02','04'][i%2])
 cfg=dict(recipes[1238],aim=.88,fov=41.,tint=16777215,wear=body,theta=r.uniform(-np.pi,np.pi),distance=r.uniform(3.35,3.8),offset=0.,height=r.uniform(.8,1.3),black=False,pants=0.,sleeve=0.)
 frames=[];labels=[]
 t=np.arange(20)/19
 for j in range(6):
  phase=r.uniform(-np.pi,np.pi,5)
  periods=r.uniform(13,22,5)
  y=np.zeros(5)
  if r.random()<.45:y[2]=r.uniform(.35,.9)
  if r.random()<.25:y[3]=r.uniform(.32,.68)
  if j>=3 and r.random()<.35:y[0]=r.uniform(.35,.66)
  amp=r.uniform(.42,.94) if j<3 else r.uniform(.63,1)
  spread=r.uniform(.07,.18);stride=r.uniform(.20,.36)
  speed=r.uniform(.85,1.5)
  for plus in (0,1):
   y[0 if j<3 else 1]=amp*plus
   a=motion(dict(y=y,phase=phase,period=periods))
   if j<3:
    # Each support foot holds still while the opposite foot advances.
    u=(t-.5)*speed
    a[:,12]=-stride*u/.105
    a[:,10]=.026*np.cos(np.pi*u)/.105
    a[:,11]+=.012*np.cos(2*np.pi*u)/.105
    for side,k in enumerate([53,80]):
     f=(u+side)%2
     p=np.minimum(f,1)
     a[:,k]=(1-2*side)*.018/.105
     a[:,k+1]=.075*np.sin(p*np.pi)**2/.105
     a[:,k+2]=-stride*(u-f-.5+2*p*p*(3-2*p))/.105
    if not plus:
     a[:,13:17]=Rotation.from_euler('y',6*np.sin(np.pi*u[:,None]),degrees=True).as_quat()*[-1,-1,1,1]
   else:
    progress=[np.ones(20),.5-.5*np.cos(t*np.pi),.5+.5*np.cos(t*np.pi)][j-3]
    a[:,11]=(-.058-.34*y[1]*progress)/.105
    for sign,k in [(1,53),(-1,80)]:
     a[:,k]=sign*spread/.105
     a[:,k-4:k]=Rotation.from_euler('y',np.full((20,1),sign*26),degrees=True).as_quat()*[-1,-1,1,1]
   frames.append(a);labels.append(y[:4].copy())
 return cfg,np.concatenate(frames),np.array(labels,'f')
@torch.inference_mode()
def run():
 audit='--audit' in sys.argv
 ren=Renderer(indoor=False)
 if not audit:
  e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
  e.load_state_dict(load_file(str(root/'work/jepa/model.safetensors')),strict=True);e.eval()
 pics=[]
 for i in ([1,14,26,51] if audit else range(112)):
  path=store/f'{i}.npy'
  if not audit and path.exists():continue
  cfg,a,y=block(i%56)
  rgb=ren.render(dict(cfg,fov=52.) if i>=56 else cfg,data=a)
  if audit:
   pics.append(np.hstack([cv2.resize(rgb[t],(102,175)) for t in (0,9,19,129,149,180,190,199)])[:,:,::-1])
   continue
  x=torch.tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
  x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
  with torch.autocast('cuda',dtype=torch.bfloat16):z=torch.cat([e(u) for u in x.split(3)]).reshape(12,10,336,768).half()
  assert torch.isfinite(z).all()
  np.save(path,z.cpu().numpy())
  if i%10==0:print(i,flush=True)
 ren.close()
 if audit:cv2.imwrite(str(dest/'audit.jpg'),np.vstack(pics))
if __name__=='__main__':run()
