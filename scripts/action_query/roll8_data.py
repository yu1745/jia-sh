"""Paired pelvic inclination, continuous 8s with independently changing hip yaw."""
from action_cache_paths import action_cache
from unified_data import np,torch,Rotation,gaussian_filter1d,render,encoder,encode,cv2,Renderer,g,sys
dest=g.out.parent/'roll8';store=action_cache('roll8')
for p in (dest,store):p.mkdir(exist_ok=True)
class Tilt:
 def __init__(self,i,sign):
  r=np.random.default_rng(51529+i)
  self.body=['01','03','05','07','08','09'][i%6] if i<128 else ['02','04'][i%2]
  self.bottom=int(r.integers(217,285)) if (i%4 in [1,2]) else 384
  t=np.arange(240)
  levels=r.uniform(8,23,4);levels[r.integers(4)]=0
  curve=gaussian_filter1d(np.repeat(levels,60),6)
  phase=r.uniform(0,6.28)
  wave=np.cos(2*np.pi*t/r.uniform(22,96)+phase)
  if i%5==1:wave=gaussian_filter1d(np.repeat([1.,-1.,1.,-1.],60),9)
  if i%5==2:wave=np.sin(phase+t*(.034+.00031*t))
  self.target=sign*curve*wave
  self.follow=r.uniform(-.38,.68)
 def edit(self,z):
  for col,factor in [(13,1),(17,self.follow)]:
   rot=Rotation.from_quat(z[:,col:col+4]*[-1,-1,1,1])
   z[:,col:col+4]=(rot*Rotation.from_euler('z',(self.target*factor)[:,None],degrees=True)).as_quat()*[-1,-1,1,1]
  z[:,11]-=.045/.105
 def observe(self,r,a,c):
  mat=r.matrices(a).transpose(0,1,3,2)
  def pos(k):
   m=mat[:,next(v for j,v in r.joint_ids.items() if r.names[j]==k)]
   return m[:,:3,:3]@r.orig[k]+m[:,:3,3]
  v=pos('LThigh')-pos('RThigh')
  self.angle=np.degrees(np.arctan2(v[:,1],np.hypot(v[:,0],v[:,2])))
  assert abs(self.target-self.angle).max()<.1
  self.yaw=np.abs((np.degrees(np.arctan2(-v[:,2],v[:,0])-c['theta'])+180)%360-180)
 def frame(self,rgb):
  if self.bottom==384:return rgb
  w=round((self.bottom-30)*224/384)
  return np.stack([cv2.resize(t[30:self.bottom,112-w//2:112-w//2+w],(224,384)) for t in rgb])
@torch.inference_mode()
def run():
 audit='--audit' in sys.argv
 ren=Renderer(indoor=True);pics=[]
 if not audit:e=encoder()
 try:
  for i in ([0,1,6,19,32,55,129,134] if audit else [*range(128,144),*range(128)]):
   row=[]
   for sign in [1,-1]:
    idx=2*i+int(sign<0)
    path=store/f'{idx}.npz'
    if path.exists() and not audit:continue
    roll=Tilt(i,sign)
    rgb,y,body=render(ren,900+i,roll=roll)
    if audit:
     for t in [30,90,150,210]:
      pic=cv2.resize(rgb[t],(106,182))[:,:,::-1].copy()
      cv2.putText(pic,f'{roll.angle[t]:+.1f}',(3,16),0,.46,(0,255,255),1,cv2.LINE_AA)
      row.append(pic)
    else:
     np.savez(store/'tmp.npz',z=encode(e,rgb).cpu().numpy(),y=y,body=body,yaw=roll.yaw,crop=roll.bottom<384)
     (store/'tmp.npz').replace(path)
   if audit:pics.append(np.hstack(row))
   elif i%10==0:print(i,flush=True)
 finally:ren.close()
 if audit:cv2.imwrite(str(dest/'audit.jpg'),np.vstack(pics))
if __name__=='__main__':run()
