"""8-second roll pairs with independently planted, alternating step targets."""
from roll8_data import Tilt,Rotation,np,gaussian_filter1d

class Combo(Tilt):
 uses_rig=True
 def __init__(self,j,sign):
  self.body=['01','03','05','07','08','09'][j%6]
  r=np.random.default_rng(692105+j)
  self.bottom=384 if r.random()<.58 else int(r.integers(224,286))
  self.mode=mode=j%7
  t=np.arange(240)
  self.beat=b=(t+r.uniform(0,40))/r.uniform(13,25)
  self.phase=r.uniform(-3,3)
  self.turn=r.uniform(39,81) if mode in (2,4,6) else r.uniform(0,21)
  self.walk=r.uniform(.09,.17) if mode in (1,3,4) else r.uniform(0,.04)
  self.spread=r.uniform(.018,.056)
  self.tap=r.uniform(.075,.16) if mode in (0,5,6) else .025
  self.lift=r.uniform(.024,.068)
  self.pitch=r.uniform(2,17)
  self.twist=r.uniform(4,21)
  self.follow=r.uniform(-.44,.52)
  self.swing=r.uniform(.4,1.)
  slow=r.choice([.45,.65,1,1.3])
  wave=np.sin(np.pi*b*slow+r.uniform(-np.pi,np.pi))
  if j%3==0:wave=np.tanh(1.7*wave)
  if j%3==1:wave=.64*wave+.36*np.cos(np.pi*b*.48)
  a=r.uniform(9,22,6);a[r.integers(6)]=0
  if j%10==2:a*=.07
  if j%10==6:a*=.45
  self.target=sign*gaussian_filter1d(wave*gaussian_filter1d(np.repeat(a,40),4),2.25)
  self.target*=min(1.,4.7/max(1e-4,abs(np.diff(self.target)).max()))
  self.arm=r.uniform(-35,-16)

 def edit(self,z,rig):
  b=self.beat
  def heading(u):return self.turn*np.sin(u*.39+self.phase)
  def center(u):
   a=self.walk*np.sin(u*.79+self.phase)
   return np.stack((a,np.zeros_like(u),.36*self.walk*np.cos(u*.75)),1)
  def rot(k,axis,d):
   z[:,k:k+4]=Rotation.from_euler(axis,d[:,None] if d.ndim==1 else d,degrees=True).as_quat()*[-1,-1,1,1]
  swing=np.cos(np.pi*(b-.5))
  theta=heading(b)
  root=center(b)
  root[:,0]-=.066*swing*np.cos(np.deg2rad(theta))
  root[:,2]+=.066*swing*np.sin(np.deg2rad(theta))
  root[:,1]=-.078-.023*np.cos(2*np.pi*b)-.052*(.5+.5*np.cos(b*1.35+self.phase))
  z[:,10:13]=root/[.105,.105,-.105]
  rot(13,'YZ',np.c_[theta+self.twist*swing,self.target])
  rot(17,'YXZ',np.c_[theta-6*swing,self.pitch*(.55+.45*np.cos(b*2.2)),self.follow*self.target])
  for s,k,col in [(1,37,53),(-1,64,80)]:
   rot(k,'z',s*np.clip(self.arm+10*np.sin(b*.98)+s*self.swing*17*swing,-40,9))
   rot(k+4,'y',-s*(33+22*np.sin(1.63*b+s)))
   u=(b-(s<0))%2
   p=np.clip((u-.06)/.88,0,1)
   blend=p*p*(3-2*p)
   prev=b-u-.5; nxt=prev+2
   foot=rig.orig[('L' if s==1 else 'R')+'Foot']
   def position(t):
    offset=np.zeros((len(t),3));offset[:,0]=s*self.spread
    offset[:,2]=self.tap*np.sin(1.48*t+self.phase)
    return center(t)+Rotation.from_euler('y',heading(t)[:,None],degrees=True).apply(foot+offset)
   goal=position(prev)*(1-blend[:,None])+position(nxt)*blend[:,None]
   goal[:,1]+=self.lift*np.sin(np.pi*p)**2
   z[:,col:col+3]=(goal-foot)/[.105,.105,-.105]
   rot(col-4,'y',np.full(240,s*15))
   rot(col+3,'y',heading(prev)*(1-blend)+heading(nxt)*blend+s*15)

def audit():
 from roll8_data import Renderer,render,g,cv2
 import json
 from natural import scale_rig
 from contact import align_targets
 dst=g.out.parent/'roll_scale'/'steps';dst.mkdir(parents=True,exist_ok=True)
 ren=Renderer(indoor=True)
 rng=np.random.default_rng(55819)
 ids=[int(rng.choice(np.arange(i,336,7))) for i in range(7)]+[int(rng.integers(336,352)),22]
 rows=[];pics=[]
 try:
  for j in ids:
   obj=Combo(j,1)
   rgb,y,_=render(ren,4000+3*j,roll=obj)
   row=[]
   for t in (15,51,int(np.argmax(abs(obj.target))),135,169,221):
    pic=cv2.resize(rgb[t],(118,202))[:,:,::-1].copy()
    cv2.putText(pic,f'{j} {obj.angle[t]:+.1f}',(2,16),0,.41,(20,245,245),1,cv2.LINE_AA)
    row.append(pic)
   pics.append(np.hstack(row))
  cv2.imwrite(str(dst/'samples.jpg'),np.vstack(pics))
  print(ids,flush=True)
  for j in range(352):
   pair=[]
   for sign in [1,-1]:
    obj=Combo(j,sign)
    orig,_=ren.load(obj.body)
    rig,_=scale_rig(orig,*np.random.default_rng(8149+4840+3*j).uniform([.91,.94,.9],[1.09,1.06,1.10]))
    z=np.tile(g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0],(240,1))
    obj.edit(z,rig)
    assert np.isfinite(z).all() and np.abs(obj.target).max()<=23
    assert np.max(np.minimum(z[:,54],z[:,81]))<.0001
    z,_=align_targets(rig,z)
    obj.observe(rig,z,dict(theta=0))
    pair.append(obj.angle)
   assert abs(pair[0]+pair[1]).max()<.01
   rows.append([j,j%7,float(abs(pair[0]).max()),float(abs(np.diff(pair[0])).max())])
  (dst/'report.json').write_text(json.dumps(dict(previews=ids,rows=rows),indent=1))
  print(np.max(rows,0),flush=True)
 finally:ren.close()

if __name__=='__main__':audit()
