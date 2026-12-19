"""Paired squat and weight-transfer phrases, 30 Hz, fixed supporting feet."""
from roll8_data import Tilt, np, Rotation, cv2, g, Renderer, render
import json

class Combo(Tilt):
 uses_rig=True
 kinds=['deep','hold','rebound','alternating','shallow','hinge','sink-rise','stagger']
 def __init__(self,j,sign):
  self.j=j
  r=np.random.default_rng(1973044+j)
  self.body=['01','03','05','07','08','09'][j%6]
  self.bottom=384 if r.random()<.5 else int(r.integers(224,285))
  t=np.arange(240)/30
  def ease(x):
   x=np.clip(x,0,1)
   return x*x*(3-2*x)
  a,b=r.uniform(.2,1.3),r.uniform(5.2,6.6)
  gate=ease((t-a)/r.uniform(.58,1.4))*ease((b+1-t)/r.uniform(.65,1.3))
  p=r.uniform(0,6.28)+2*np.pi*t/r.uniform(1.05,2.7)
  p+=.33*np.sin(t*r.uniform(.8,2))
  rhythm=(1+np.cos(p))/2
  k=j%8
  self.kind=self.kinds[k]
  self.depth=gate*[
    r.uniform(.37,.45)*(.68+.32*rhythm),
    r.uniform(.26,.425)*np.ones_like(t),
    .15+.155*(1+np.cos(1.6*p))/2,
    .175+.04*np.cos(2*p),
    .045+.11*rhythm,
    .11+.135*rhythm,
    .04+.345*(1+np.sin(.6*p))/2,
    .18+.07*np.cos(p),
   ][k]
  self.shift=(.116 if k in [3,7] else r.uniform(.012,.065))*gate*np.sin(p)
  self.spread=r.uniform(.085,.139) if k!=3 else .166
  self.split=r.uniform(.083,.136) if k==7 else 0
  self.pitch=33*self.depth+gate*r.uniform(-4,6)+(25 if k==5 else 8)*gate*(1-rhythm)
  self.yaw=r.uniform(3,19)*np.sin(.73*p+r.uniform(0,6.28))
  self.upper=r.uniform(-9,9)*np.cos(p)+self.yaw*r.uniform(-.3,.7)
  self.twist=r.uniform(4,13)*np.sin(.68*p)
  phase=r.uniform(0,2*np.pi)
  u=p*r.choice([.5,.75,1,1.2])+phase
  style=r.integers(4)
  wave=[np.sin(u),np.tanh(1.6*np.sin(u)),np.sin(u)*(.82+.18*np.sin(.4*p)),np.sin(.67*u+.2*np.sin(t))][style]
  level=r.uniform(9,22.9)
  if j%11==3:level=r.uniform(.2,2.3)
  elif j%11==7:level=r.uniform(2.4,8)
  self.target=sign*level*wave*(r.uniform(.35,.55)+.45*gate)
  self.target*=min(1.,4.7/np.max(np.abs(np.diff(self.target))))
  self.arm=r.uniform(6,23)*np.cos(p*r.uniform(.44,1)+phase)
  self.rest=r.uniform(-34.,-11.)
  self.flex=r.uniform(15,26)
 def edit(self,z,rig):
  z[:]=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0]
  def rot(k,axis,*values):
   z[:,k:k+4]=Rotation.from_euler(axis,np.column_stack(values),degrees=True).as_quat()*[-1,-1,1,1]
  L=np.mean([sum(np.linalg.norm(rig.orig[s+b]-rig.orig[s+c]) for b,c in [('Thigh','Calf'),('Calf','Foot')]) for s in 'LR'])
  z[:,10]=self.shift/.105
  z[:,11]=-L*(.072+self.depth)/.105
  z[:,12]=.17*self.depth/.105
  rot(13,'YZ',self.yaw,self.target)
  rot(17,'YXZ',self.upper,self.pitch,self.twist)
  rot(21,'x',-.25*self.pitch)
  for s,k,col in [(1,37,53),(-1,64,80)]:
   z[:,col]=s*self.spread/.105
   z[:,col+2]=s*self.split/.105
   rot(col-4,'y',s*(12+self.depth*24))
   rot(col+3,'y',s*(self.flex+0*self.depth))
   rot(k,'z',s*(self.rest+20*self.depth)+self.arm)
   rot(k+4,'y',-s*(20+50*self.depth))

def audit():
 d=g.out.parent/'roll_scale/squat'
 d.mkdir(parents=True,exist_ok=True)
 rng=np.random.default_rng(12881)
 selected=[int(rng.integers(42))*8+i for i in range(8)]
 rows=[]
 ren=Renderer(indoor=True)
 params=[]
 try:
  for j in range(352):
   plus=Combo(j,1);minus=Combo(j,-1)
   rig,_=ren.load(plus.body)
   assert np.allclose(plus.target,-minus.target) and abs(plus.target).max()<=23
   zz=[]
   for obj in [plus,minus]:
    z=np.empty((240,87),'f')
    obj.edit(z,rig)
    assert np.isfinite(z).all() and (np.ptp(z[:,53:56],axis=0)==0).all() and (np.ptp(z[:,80:83],axis=0)==0).all()
    zz.append(z)
   assert np.array_equal(zz[0][:,:13],zz[1][:,:13]) and np.array_equal(zz[0][:,17:],zz[1][:,17:])
   params.append([j,plus.kind,float(plus.depth.max()),float(abs(plus.target).max()),float(abs(np.diff(plus.target)).max())])
  (d/'screen.json').write_text(json.dumps(params))
  (d/'selected.json').write_text(json.dumps(selected))
  for j in selected:
   a=Combo(j,1);a.bottom=384
   rgb,y,_=render(ren,4001+3*j,roll=a)
   row=[]
   for t in [10,55,80,120,157,184,227]:
    p=cv2.resize(rgb[t],(107,183))[:,:,::-1].copy()
    cv2.putText(p,f'{j} {a.angle[t]:+.0f}',(2,14),0,.41,(20,255,255),1,cv2.LINE_AA)
    row.append(p)
   rows.append(np.hstack(row))
   print(j,a.kind,flush=True)
 finally:ren.close()
 cv2.imwrite(str(d/'audit.jpg'),np.vstack(rows))
if __name__=='__main__':audit()
