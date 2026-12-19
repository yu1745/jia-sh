"""Opposite pelvic roll on otherwise matched clips; signed labels from post-IK hips."""
from action_cache_paths import action_cache
from knee_targets import compute
from natural import g,np,Renderer,recipes,scale_rig,calibrate,align_targets,score,cv2,copy,torch,backbone,load_file,sys
dest=g.out.parent/'roll'
cache=action_cache('roll')
for folder in [dest,cache]:folder.mkdir(exist_ok=True,parents=True)
def sample(ren,i,geometry=False):
 r=np.random.default_rng(202130+i)
 body=['01','03','05','07','08','09'][i%6] if i<48 else ['02','04'][i%2]
 orig,items=ren.load(body)
 rig,pre=scale_rig(orig,*r.uniform([.91,.94,.9],[1.09,1.06,1.1]))
 cal=calibrate(rig)
 cfg=dict(recipes[1238],aim=.89,height=.89,seed=7130+i,offset=r.uniform(-.06,.06),distance=r.uniform(3.28,3.8),wear=body,theta=r.uniform(-np.pi,np.pi),fov=41.,tint=16777215,black=False,pants=0.,sleeve=0.)
 acts=[];target=[]
 t=np.arange(20)-9.5
 for j in range(6):
  y=np.zeros(5)
  for k in range(4):
   if r.random()<.42:y[k]=r.uniform(.35,.94)
  a=g.motion(dict(y=y,period=r.uniform(13,21,5),phase=r.uniform(-3,3,5)))
  frac=np.clip((-.105*a[:,11]-.058)/.19,0,1)
  a[:,11]=-(r.uniform(.045,.065)+.29*frac)/.105
  spread=r.uniform(.025,.10)
  a[:,53]=spread/.105;a[:,80]=-spread/.105
  amplitude=r.uniform(6,23)
  curve=amplitude*(np.ones(20) if j%3==0 else np.cos(t*2*np.pi/r.uniform(19,45)+r.uniform(-1.1,1.1)))
  follow=r.uniform(-.25,.78)
  for sign in r.permutation([-1,1]):
   b=a.copy()
   for k,gain in [(13,1),(17,follow)]:
    rot=g.Rotation.from_quat(b[:,k:k+4]*[-1,-1,1,1])
    delta=g.Rotation.from_euler('z',(curve*sign*gain)[:,None],degrees=True)
    b[:,k:k+4]=(rot*delta).as_quat()*[-1,-1,1,1]
   acts.append(b);target.extend(curve*sign)
 a,_=align_targets(rig,np.concatenate(acts))
 mat=rig.matrices(a).transpose(0,1,3,2)
 def hip(side):
  name=side+'Thigh'
  M=mat[:,next(v for k,v in rig.joint_ids.items() if rig.names[k]==name)]
  return M[:,:3,:3]@rig.orig[name]+M[:,:3,3]
 v=hip('L')-hip('R')
 roll=np.degrees(np.arctan2(v[:,1],np.hypot(v[:,0],v[:,2])))
 assert np.max(abs(roll-target))<.1
 if geometry:return cfg,v,roll
 w,f=score(body,a,calibration=cal)
 span=np.ptp(f[:,:,0],axis=1)
 w[:,0]=np.clip(span/80,0,1)*np.clip((span-12)/12,0,1)
 w[:,1]=compute(f)[2]
 signed=roll.reshape(12,20)[:,8:12].mean(1)
 labels=np.column_stack([w,signed/50+.5]).astype('f')
 skin=copy.copy(rig);skin.matrices=lambda data:pre@rig.matrices(data)
 ren.cache[body]=(skin,items)
 try:rgb=ren.render(cfg,data=a)
 finally:ren.cache[body]=(orig,items)
 return rgb,labels,roll
@torch.inference_mode()
def run():
 audit='--audit' in sys.argv
 ren=Renderer(indoor=True)
 if not audit:
  e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
  e.load_state_dict(load_file(str(g.root/'work/jepa/model.safetensors')),strict=True);e.eval()
 pics=[]
 for i in ([0,11,26,41,49] if audit else range(64)):
  path=cache/f'{i}.npz'
  if path.exists() and not audit:continue
  rgb,y,roll=sample(ren,i)
  if audit:
   pics.append(np.hstack([cv2.resize(rgb[t],(118,202)) for t in (9,29,49,69,89,109)])[:,:,::-1])
   print(i,(50*y[:6,4]-25).round(1))
   continue
  x=torch.tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
  x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
  with torch.autocast('cuda',dtype=torch.bfloat16):z=e(x).reshape(12,10,336,768).half()
  assert torch.isfinite(z).all()
  np.savez(cache/'part.npz',z=z.cpu().numpy(),y=y,roll=roll)
  (cache/'part.npz').replace(path)
  if i%10==0:print('encoded',i,flush=True)
 ren.close()
 if audit:cv2.imwrite(str(dest/'audit.jpg'),np.vstack(pics))
if __name__=='__main__':run()
