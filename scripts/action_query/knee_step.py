from knee_features import d,model,seeds,torch,np
from natural import Renderer,sample,g,scale_rig,calibrate,score,align_targets,backbone,load_file,recipes,dest
import cv2,sys
def make(ren,i):
 r=np.random.default_rng(i+123605)
 key=['01','03','05','07','08','09'][i%6] if i<18 else ['02','04'][i%2]
 orig,items=ren.load(key)
 rig,pre=scale_rig(orig,*r.uniform([.91,.94,.90],[1.09,1.06,1.1]))
 cal=calibrate(rig)
 cfg=dict(recipes[1238],aim=.89,height=.89,seed=5012+i,offset=0.,distance=r.uniform(3.35,3.8),wear=key,theta=r.choice([0,1.57,-1.57,3.14])+r.uniform(-.6,.6),fov=41.,tint=16777215,black=False,pants=0.,sleeve=0.)
 acts=[]
 for j in range(12):
  mag=r.uniform(.3,.95)
  c=dict(y=[0,0,r.uniform(.15,.95),r.uniform(0,.35),0],phase=r.uniform(-3,3,5),period=r.uniform(16,26,5))
  a=g.motion(c)
  v=np.linspace(-1,1,20)
  u=np.cos(np.pi*v/2)**2
  a[:,53]=.03/.105;a[:,80]=-.03/.105
  if j%3!=2:
   sign=r.choice([-1,1]);k=53 if sign==1 else 80
   a[:,10]=-sign*.092*u/.105
   a[:,11]=-(.016+u*r.uniform(.012,.065))/.105
   a[:,k+1]=r.uniform(.12,.29)*u/.105
   a[:,k+2]=r.uniform(.14,.37)*u/.105
  else:
   a[:,11]=-(.016+.36*mag*(u if j%2 else 1))/.105
   a[:,53]=.115/.105;a[:,80]=-.115/.105
  yaw=(v*r.uniform(-65,65)+r.uniform(-12,12))*mag
  for k in (13,17):
   rot=g.Rotation.from_quat(a[:,k:k+4]*[-1,-1,1,1])
   a[:,k:k+4]=(g.Rotation.from_euler('y',yaw[:,None],degrees=True)*rot).as_quat()*[-1,-1,1,1]
  acts.append(a)
 a,_=align_targets(rig,np.concatenate(acts))
 w,f=score(key,a,calibration=cal)
 import copy
 skin=copy.copy(rig);skin.matrices=lambda data:pre@rig.matrices(data)
 ren.cache[key]=(skin,items)
 try:rgb=ren.render(cfg,data=a)
 finally:ren.cache[key]=(orig,items)
 return rgb,f
@torch.inference_mode()
def run():
 ren=Renderer(indoor=True)
 if '--audit' in sys.argv:
  pics=[]
  for i in [0,5,11,18]:
   rgb,f=make(ren,i)
   pics.append(np.hstack([cv2.resize(rgb[t],(108,186)) for t in (0,5,10,15,19,30,50)])[:,:,::-1])
  cv2.imwrite(str(dest.parent/'knee/step.jpg'),np.vstack(pics))
  ren.close();return
 e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(g.root/'work/jepa/model.safetensors')),strict=True);e.eval()
 heads=[model(s).cuda() for s in seeds]
 values=[]
 def save(m,inputs,out):values.append(out.view(-1,4,256)[:,1].float())
 for h in heads:h.head[0].register_forward_hook(save)
 rows=[];frames=[];pred=[]
 for i in range(24):
  rgb,f=make(ren,i)
  x=torch.tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
  x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
  values.clear()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=e(x).reshape(12,10,336,768).half()
   pred.append(torch.stack([m(z)[:,1] for m in heads]).cpu().numpy())
  frames.append(f);rows.append(torch.stack(values).cpu().numpy())
 np.savez(d/'steps.npz',x=np.concatenate(rows,1),p=np.concatenate(pred,1),f=np.concatenate(frames))
 ren.close()
if __name__=='__main__':run()
