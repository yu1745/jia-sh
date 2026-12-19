"""Paired views with changed rest skeletons, post-IK targets and natural standing."""
from action_cache_paths import action_cache
from audit_scores import g,landmarks,score,block,np,plan
from four_data import Renderer,recipes,torch,backbone,load_file,sys
from contact import align_targets
import cv2,copy
dest=g.out.parent/'natural'
cache=action_cache('natural_scene')
for p in (dest,cache):p.mkdir(exist_ok=True,parents=True)
def scale_rig(original,leg,upper,width):
 r=copy.copy(original)
 h=r.orig['Pelvis'][1]
 r.orig={};pre=[]
 for j,parent,key,o in original.tree:
  sy=leg if o[1]<h-.001 else upper
  M=np.diag([width,sy,1.,1.])
  M[1,3]=(leg-sy)*h
  r.orig[key]=M[:3,:3]@o+M[:3,3]
  if j in original.joint_ids:pre.append((original.joint_ids[j],M.T))
 r.tree=[(j,p,key,r.orig[key]) for j,p,key,_ in original.tree]
 pre=np.stack([m for _,m in sorted(pre)]).astype('f')
 return r,pre
def calibrate(r):
 a=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[:3]
 L=np.mean([sum(np.linalg.norm(r.orig[s+b]-r.orig[s+c]) for b,c in [('Thigh','Calf'),('Calf','Foot')]) for s in 'LR'])
 a[:,11]=-.016*L/.105
 a[:,53]=.03/.105;a[:,80]=-.03/.105
 a[1,11]=-.475*L/.105
 a[2,17:21]=g.Rotation.from_euler('x',45,degrees=True).as_quat()*[-1,-1,1,1]
 return r,L,landmarks(r,a)
def sample(ren,i,geometry=False,*,edit=None,primary=False,wear=None,observe=None):
 rng=np.random.default_rng(8149+i)
 c,a,_=block(i)
 if wear is not None:c=dict(c,wear=wear)
 body=c['wear'];orig,items=ren.load(body)
 factors=rng.uniform([.91,.94,.90],[1.09,1.06,1.10])
 r,pre=scale_rig(orig,*factors)
 cal=calibrate(r);L=cal[1]
 a=a.reshape(12,20,87)
 for j in range(0,12,2):
  if j<6 and (j!=0 or i%2):
   a[j:j+2,:,11]+=.016/.105
   continue
  if j==0:
   d=dict(phase=rng.uniform(-3,3,5),period=rng.uniform(14,24,5))
   for k in (0,1):a[k]=g.motion(dict(d,y=[rng.uniform(.4,.96)*k,0,0,0,0]))
  offset=rng.uniform(.012,.036)*L
  spread=rng.uniform(.01,.065)
  for k in (j,j+1):
   frac=np.clip((-.105*a[k,:,11]-.058)/.34,0,1)
   a[k,:,11]=-(offset+frac*.445*L)/.105
   for sign,col in [(1,53),(-1,80)]:
    a[k,:,col]=sign*(spread+.10*frac)/.105
  if j>=6:
   # Keep feet planted throughout a descent and its paired control.
   for sign,col in [(1,53),(-1,80)]:a[j:j+2,:,col]=sign*(spread+.064)/.105
 if edit is not None:edit(a,r)
 a,_=align_targets(r,a.reshape(240,87))
 if observe is not None:observe(r,a,c)
 w,f=score(body,a,calibration=cal)
 cfg=dict(c,seed=5940+i,height=.89,aim=.89,distance=rng.uniform(3.35,3.8))
 if geometry:return cfg,g.Rotation.from_quat(a[:,13:17]*[-1,-1,1,1]).as_matrix()[:,:,0]
 skinned=copy.copy(r)
 skinned.matrices=lambda data:pre@r.matrices(data)
 ren.cache[body]=(skinned,items)
 try:
  rgb=ren.render(cfg,data=a)
  if not primary and not i%2:other=ren.render(dict(cfg,fov=52.),data=a)
 finally:ren.cache[body]=(orig,items)
 assert np.isfinite(w).all()
 if primary:return rgb,w,f,factors
 if i%2:
  crop=rgb[:,32:242,51:174]
  other=np.stack([cv2.resize(t,(224,384)) for t in crop])
 return (rgb,other),w,f,factors
@torch.inference_mode()
def run():
 audit='--audit' in sys.argv
 ren=Renderer(indoor=True)
 if not audit:
  e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
  e.load_state_dict(load_file(str(g.root/'work/jepa/model.safetensors')),strict=True);e.eval()
 pics=[]
 for i in ([0,8,17,26,39,51] if audit else range(56)):
  path=cache/f'{i}.npz'
  if path.exists() and not audit:continue
  images,w,f,factors=sample(ren,i)
  if audit:
   pics.append(np.hstack([cv2.resize(images[k][t],(110,188)) for k,t in [(0,0),(0,84),(0,120),(0,147),(0,180),(0,199),(1,147)]])[:,:,::-1])
   print(i,factors.round(2),w[[0,6,7],1].round(2),f[0,0,8].round(1))
   continue
  zs=[]
  for rgb in images:
   x=torch.tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
   x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
   with torch.autocast('cuda',dtype=torch.bfloat16):z=e(x).reshape(12,10,336,768).half()
   assert torch.isfinite(z).all()
   zs.append(z.cpu().numpy())
  np.savez(cache/'part.npz',z=np.stack(zs),w=w,f=f,factors=factors)
  (cache/'part.npz').replace(path)
  if i%5==0:print('encoded',i,flush=True)
 ren.close()
 if audit:cv2.imwrite(str(dest/'audit.jpg'),np.vstack(pics))
if __name__=='__main__':run()
