from augment import *
from rooms import STYLES
import time,os
root=P/'hip1024';root.mkdir(exist_ok=True)
report=H/'hip1024';report.mkdir(exist_ok=True)
qc=np.loadtxt(H/'quarantine.csv',delimiter=',')
pool=np.flatnonzero((qc[:1196,2]==0)&(qc[:1196,4]<.30))
assert not set(lab['ids'][pool])&set(lab['ids'][1196:])
def make(i):
 r=np.random.default_rng([31573,i])
 t=np.arange(240)/30
 mode=i%8
 for retry in range(100):
  row=int(r.choice(pool));c=recipes[row].copy()
  a=motion(c).copy()
  theta=r.choice([0,np.pi/2,-np.pi/2,np.pi])+r.uniform(-.72,.72)
  c.update(seed=824000+i,bgseed=int(r.integers(10000000)),room=str(r.choice(STYLES)),theta=float(theta),wear=str(r.choice(['01','03','05','07','08','09'])),black=bool(r.random()<.14),sleeve='0',pants='0',aim=.94,height=float(r.uniform(.83,1.08)),distance=float(r.uniform(2.84,3.35)),offset=float(r.uniform(-.045,.045)),fov=44.)
  c['aim']=c['height']
  freq=r.uniform(.52,1.56)
  phase=2*np.pi*freq*t+r.uniform(-3,3)+r.uniform(0,.64)*np.sin(t*r.uniform(1,3))
  wave=np.sin(phase)
  env=np.interp(t,np.arange(10),r.uniform(.35,1,10))
  if mode in (2,4):env*=ramp(np.sin(t*1.6+r.uniform(-3,3)),-.6,.5)
  env=gf(env,3)
  amp=r.uniform(22,39)
  yaw=amp*env*wave if mode<6 else 0*t
  opp=r.uniform(-18,10) if mode in [1,3,4] else r.uniform(-5,5)
  chest=opp*np.sin(phase+r.uniform(-.65,.65)) if mode<6 else (wave*27 if mode==6 else wave*3)
  if mode==5:yaw*=.58
  phase2=phase+r.uniform(0,6.28)
  f=(1+np.cos(phase2))*.5
  squat=(.11 if mode in [1,4,7] else .038)*f
  lean=(r.uniform(22,38)*f if mode in [2,3,7] else r.uniform(-6,13)*f)
  pitch=lean*.45+wave*r.uniform(-5,5)
  lateral=r.uniform(.01,.085)*np.sin(phase2)
  a[:,10:13]=np.stack([lateral,-.043-squat,.0024*lean],1)/.105
  def rotate(k,x,y,z):
   a[:,k:k+4]=Rotation.from_euler('YXZ',np.stack([y,x,z],1),degrees=True).as_quat()*sign
  rotate(13,pitch,yaw,wave*r.uniform(-7,7))
  rotate(17,lean,chest*.7,wave*r.uniform(-7,7))
  rotate(21,-lean*.19,chest*.3,0*t)
  spread=r.uniform(.01,.125);stagger=r.uniform(-.075,.075)
  for k,s in [(53,1),(80,-1)]:
   a[:,k:k+3]=[s*spread/.105,0,s*stagger/.105]
   for col in (k-4,k+3):a[:,col:col+4]=[0,0,0,1]
  j,d,q=positions(c,a)
  check=pd.checks(j,c);gap=float(audit(j).max())
  slip=float(np.linalg.norm(np.diff(j[:,15:17][:,:,[0,2]],axis=0),axis=-1).max())
  if check['flags'] or gap>.26 or slip>.007 or d.max()>.005:continue
  y=pd.labels(j,slice(0,240),c['theta'])[:,13].copy()
  hit=int((abs(y)>=.35).sum())
  if (mode<5 and hit<16) or (mode>=6 and hit>0) or not np.isfinite(y).all():continue
  return c,a,y,dict(i=i,source=row,mode=mode,attempt=retry,peak=gap,slip=slip,active=hit,frequency=freq,amp=amp,wear=c['wear'],theta=theta,room=c['room'])
 raise RuntimeError(i)
def review():
 ren=Renderer(indoor=True);pics=[]
 for i in [*range(8),*np.random.default_rng(42).choice(np.arange(8,1024),8,replace=False)]:
  c,a,y,m=make(int(i));rgb=ren.render(c,data=a)
  f=int(abs(y).argmax()) if m['active'] else 90
  pic=cv.resize(np.hstack([rgb[max(f-6,0)],rgb[f],rgb[min(f+6,239)]]),(288,165))
  cv.putText(pic,f"{i} {y[f]:+.2f}",(4,16),0,.46,(255,50,5),1)
  pics.append(pic);print(m,flush=True)
 cv.imwrite(str(report/'review.jpg'),np.vstack([np.hstack(pics[n:n+4]) for n in range(0,16,4)])[:,:,::-1])
if __name__=='__main__':review()
