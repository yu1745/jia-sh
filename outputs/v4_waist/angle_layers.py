"""Matched, independent 20-frame clips. Extract each block once, without the V4 readout."""
from pathlib import Path
import numpy as np,sys,json,time
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
R=H.parents[1];D=H/'angle_layers';D.mkdir(exist_ok=True)
C=R/'cache/v4_waist/angle_layers';C.mkdir(exist_ok=True,parents=True)
bodies=['01','02','03','04','05','07','08','09']
views=[0,90,180]
amps=np.arange(0,41,5)
def make(deg):
 t=np.arange(20);rows=[];angles=[]
 for pose in range(3):
  for j,period in enumerate([20,16,24,28]):
   a=np.zeros((20,87),'f')
   for k in [13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83]:a[:,k+3]=1
   def setq(k,ax,x):a[:,k:k+4]=Rotation.from_euler(ax,np.broadcast_to(x,(20,))[:,None],degrees=True).as_quat()*[-1,-1,1,1]
   # Both extrema land on whole frames; vary phase, period and direction.
   peak=[4,8,2,4][j]
   yaw=(-1)**j*deg*np.cos(2*np.pi*(t-peak)/period)
   setq(13,'y',yaw);angles.extend(yaw)
   a[:,11]=(-.065-(.05+.045*np.cos(t*.32) if pose==2 else 0))/.105
   for side,k,f in [(1,37,53),(-1,64,80)]:
    a[:,f]=side*.09/.105
    arm=[-18,40+24*np.sin(t*.28+side),5+17*np.cos(t*.33+side)][pose]
    setq(k,'z',arm*side)
   rows.append(a)
 return np.concatenate(rows),np.array(angles)
def verify(rig,a,angles):
 mat=rig.matrices(a).transpose(0,1,3,2)
 def point(n):
  m=mat[:,rig.joint_ids[next(j for j in rig.joints if rig.names[j]==n)]]
  return m[:,:3,:3]@rig.orig[n]+m[:,:3,3]
 def yaw(k):
  v=point('L'+k)-point('R'+k)
  b=rig.orig['L'+k]-rig.orig['R'+k]
  return np.rad2deg(np.arctan2(-v[:,2],v[:,0])-np.arctan2(-b[2],b[0]))
 err=np.max(abs(yaw('Thigh')-yaw('UpperArm')-angles))
 slip=max(np.linalg.norm(np.ptp(point(k+'Foot'),axis=0)) for k in 'LR')
 assert err<.01 and slip<.002,(err,slip)
 return err,slip
def run():
 import cv2,torch
 from restart_rgb import Renderer,recipes,backbone,load_file
 ren=Renderer(indoor=False)
 c=dict(recipes[1238],distance=3.25,aim=.9,height=.95,offset=0.,fov=41.,black=False,sleeve='0',pants='0',tint=16777215)
 (D/'recipe.json').write_text(json.dumps(c))
 buf=[]
 e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(R/'work/jepa/model.safetensors')),strict=True);e.eval()
 def hook(m,args,output):
  h=torch.nn.functional.layer_norm(output[0].float(),(768,),eps=1e-6).reshape(12,10,336,768)
  # Per-channel temporal RMS about each patch's own mean, then pool patches.
  var=h.var(1,unbiased=False)
  buf.append(torch.cat([var.mean(1).sqrt(),var.mean(2).sqrt(),h.mean((1,2))],1))
 for block in e.blocks:block.register_forward_hook(hook)
 start=time.time()
 with torch.inference_mode():
  for i,key in enumerate(bodies):
   rig,_=ren.load(key)
   for view in views:
    for d in amps:
     file=C/f'{key}_{view}_{d}.npz'
     if file.exists():continue
     a,ang=make(d);err,slip=verify(rig,a,ang)
     rgb=ren.render(dict(c,wear=key,theta=np.deg2rad(view)),data=a)
     if d in (0,20,40):
      cv2.imwrite(str(C/f'{key}_{view}_{d}.jpg'),np.hstack([rgb[4],rgb[84],rgb[164]])[:,:,::-1])
     x=torch.as_tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
     pix=x.var(1,unbiased=False).mean((1,2,3)).sqrt()
     x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
     buf.clear()
     with torch.autocast('cuda',dtype=torch.bfloat16):e(x)
     z=torch.stack(buf)
     assert z.shape==(12,12,1872) and torch.isfinite(z).all()
     np.savez(C/'tmp.npz',z=z.cpu().numpy(),pix=pix.cpu().numpy(),err=err,slip=slip)
     (C/'tmp.npz').replace(file)
    print(key,view,round(time.time()-start,1),err,slip,flush=True)
 ren.close()
if __name__=='__main__':run()
