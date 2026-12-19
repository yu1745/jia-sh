"""Asynchronous counterrotation and arm sweeps, including pelvis occlusion."""
from roll8_data import Tilt,Rotation,np,gaussian_filter1d,Renderer,render,cv2,dest,g
from rig import align
import json

folder=dest.parent/'roll_scale'/'arms'
class Combo(Tilt):
 uses_rig=True
 def __init__(self,j,sign):
  self.j=j
  self.body=['01','03','05','07','08','09'][j%6]
  r=np.random.default_rng(744231+j)
  self.bottom=384 if j%4<2 else int(r.integers(220,284))
  t=np.arange(240)
  self.period=r.uniform(35,119)
  p=t*(2*np.pi/self.period)+r.uniform(0,6.28)
  self.pattern=int(r.integers(6))
  w=[np.cos(p),np.cos(p*.59),np.tanh(2.4*np.cos(p)),.72*np.sin(p)+.28*np.sin(2*p+1.4),
     np.sin(p+.9*np.sin(.035*t)),np.sign(np.sin(p))*np.abs(np.sin(p))**2][self.pattern]
  self.neutral=j%11==3
  self.amp=r.uniform(.5,2) if self.neutral else r.uniform(12,22.95)
  env=r.uniform(.54,1.,4);env[r.integers(4)]=r.uniform(.01,.3)
  self.target=sign*self.amp*gaussian_filter1d(w*np.repeat(env,60),2.6)
  self.yaw=r.uniform(7,29)*np.cos(p+r.uniform(-1,1))
  self.chest=r.uniform(6,14)*np.sin(p*r.choice([.5,1,1.5])+r.uniform(-3,3))
  self.sway=r.uniform(4,17)*np.sin(p+r.uniform(-3,3))
  self.depth=r.uniform(.025,.15)*(.5+.5*np.cos(p*r.choice([1,1.5,2])))
  self.pitch=r.uniform(3,18)*np.sin(.6*p)+6
  self.style=int(r.integers(5))
  self.lift=[]
  for s in [1,-1]:
   q=t*2*np.pi/r.uniform(86,176)+r.uniform(-3,3)
   v=.5+.5*np.tanh(1.7*np.sin(q))
   if self.style==0:v*=.12
   if self.style==1 and s==-1:v*=.22
   if self.style==2:v=.5+.5*np.tanh((120-t)/17)
   if self.style==3:v=.2+.8*v
   self.lift.append(v)
  self.spread=r.uniform(.026,.096)

 def edit(self,z,rig):
  z[:]=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0]
  def put(k,x):z[:,k:k+4]=x.as_quat()*[-1,-1,1,1]
  put(13,Rotation.from_euler('YZ',np.c_[self.yaw,self.target],degrees=True))
  put(17,Rotation.from_euler('YXZ',np.c_[self.chest,self.pitch,self.sway],degrees=True))
  put(25,Rotation.from_euler('z',(-.4*self.sway)[:,None],degrees=True))
  z[:,11]=-(.095+self.depth)/.105
  for s,k,v in zip([1,-1],[37,64],self.lift):
   z[:,k+16]=s*self.spread/.105
   put(k+12,Rotation.from_euler('y',np.full((240,1),s*17),degrees=True))
   put(k+19,Rotation.from_euler('y',np.full((240,1),s*17),degrees=True))
   rest=np.broadcast_to([s*.814,-.581,0],(240,3))
   angle=np.deg2rad(4+133*v)
   a=np.c_[s*np.sin(angle),-np.cos(angle),.60-.39*v]
   b=np.c_[s*(-.56+.40*v+.86*np.sin(np.pi*v)),-.85+1.96*v,.49+.27*np.sin(np.pi*v)]
   arm=Rotation.from_matrix(align(rest,a))
   fore=Rotation.from_matrix(align(rest,b))
   put(k,arm);put(k+4,arm.inv()*fore)

def audit():
 folder.mkdir(parents=True,exist_ok=True)
 ids=np.random.default_rng(3748).choice(336,10,replace=False)
 table=[];images=[]
 for i in range(352):
  obj=Combo(i,1)
  z=np.zeros((240,87),'f');obj.edit(z,None)
  opposite=Combo(i,-1);q=z.copy();opposite.edit(q,None)
  assert np.array_equal(obj.target,-opposite.target)
  assert np.array_equal(z[:,17:],q[:,17:]) and np.isfinite(z).all()
  assert max(abs(obj.target))<=23
  table.append([i,obj.pattern,obj.style,obj.neutral,float(abs(obj.target).max()),float(abs(np.diff(obj.target)).max())])
 (folder/'parameters.json').write_text(json.dumps(table))
 print('max velocity',np.max(np.asarray(table)[:,-1]),'IDs',ids,flush=True)
 ren=Renderer(indoor=True)
 try:
  for i in [*ids,30,34,56,99,109,133]:
   obj=Combo(int(i),1)
   rgb,y,b=render(ren,4002+3*int(i),roll=obj)
   row=[]
   for t in (15,70,100,135,182,214):
    a=cv2.resize(rgb[t],(104,178))[:,:,::-1].copy()
    cv2.putText(a,f'{i} {obj.angle[t]:+.1f}',(2,14),0,.41,(20,230,240),1,cv2.LINE_AA)
    row.append(a)
   images.append(np.hstack(row))
 finally:ren.close()
 cv2.imwrite(str(folder/'sample.jpg'),np.vstack(images))
if __name__=='__main__':audit()
