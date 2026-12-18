from bulk_hip import *
import hashlib
folder=P/'remix4096';path=H/'remix4096'
for p in (folder,path):p.mkdir(exist_ok=True)
hips=lab['labels'][:,:,13].astype(float)
donors=pool[(abs(hips[pool])>=.35).sum(1)>=10]
t=np.arange(240)
fade=ramp(np.minimum(t,239-t),0,13)
def rot(a,k):return Rotation.from_quat(a[:,k:k+4]*sign)
def localangle(a):
 A=rot(a,13).as_matrix()[:,:,0]
 B=(rot(a,17)*rot(a,21)).as_matrix()[:,:,0]
 return np.rad2deg(np.arctan2(A[:,0]*B[:,2]-A[:,2]*B[:,0],A[:,0]*B[:,0]+A[:,2]*B[:,2]))
def transfer(i):
 r=np.random.default_rng([81025,i])
 for retry in range(160):
  ix=int(r.choice(pool));di=int(r.choice(donors))
  if lab['ids'][ix]==lab['ids'][di]:continue
  c=recipes[ix].copy();a=motion(c).copy()
  c.update(wear=str(r.choice(['01','03','05','07','08','09'])),seed=172000+i,room=str(r.choice(STYLES)),sleeve='0',pants='0',black=bool(r.random()<.14))
  c['theta']=float(c['theta']+r.uniform(-.75,.75))
  c['aim']=c['height']=float(r.uniform(.86,1.08))
  c['distance']=max(float(c['distance']),3.1)
  c['offset']=0.
  j,d,q=positions(c,a)
  if d.max()>.005 or abs(q['correction']).max()>.24 or abs(np.diff(q['correction'])).max()>.075:continue
  if pd.checks(j,c)['flags'] or audit(j).max()>.26:continue
  # Warp a donor's signed local excursion around a genuine activation.
  src=hips[di];anchor=r.choice(np.flatnonzero(abs(src)>.349))
  rate=r.uniform(.73,1.32)
  u=anchor+(t-r.integers(55,186))*rate*r.choice([-1,1])
  u=239-abs((u%478)-239)
  raw=gf(np.interp(u,t,src),1.6)
  raw*=r.choice([-1,1])*r.uniform(23,36)/max(.3,np.percentile(abs(raw),98))
  prior=isolation(gf(j,1.05,axis=0),30)[0]
  # Retain shared turns, reduce the perturbation on airborne and single-support frames.
  guard=gf(1-.68*ramp(abs(j[:,15,1]-j[:,16,1]),.06,.28),3)
  if i%8==7:raw*=.15
  goal=guard*raw
  relative=localangle(a)
  change=gf(np.clip(goal-prior,-32,32),1.35)
  change=np.clip(change,np.minimum(-45-relative,0),np.maximum(45-relative,0))
  change*=fade
  b=a.copy()
  b[:,13:17]=(Rotation.from_euler('y',change[:,None],degrees=True)*rot(a,13)).as_quat()*sign
  assert np.array_equal(a[:,:13],b[:,:13]) and np.array_equal(a[:,17:],b[:,17:])
  v,d,q=positions(c,b)
  if d.max()>.005 or abs(q['correction']).max()>.24 or abs(np.diff(q['correction'])).max()>.075:continue
  gap=audit(v).max()
  if gap>.26 or pd.checks(v,c)['flags']:continue
  diff=(v[:,15:17]-j[:,15:17])[:,:,[0,2]]
  slip=np.linalg.norm(np.diff(diff,axis=0),axis=-1).max()
  if slip>.012 or np.linalg.norm(diff,axis=-1).max()>.045:continue
  y=pd.labels(v,slice(0,240),c['theta'])[:,13].copy()
  active=int((abs(y)>=.35).sum())
  if not np.isfinite(y).all() or (i%8!=7 and active<12) or (i%8==7 and active>4):continue
  m=dict(i=i,recipient=ix,donor=di,id=int(lab['ids'][ix]),source=int(lab['ids'][di]),rate=rate,attempt=retry,slip=float(slip),gap=float(gap),active=active,wear=c['wear'],room=c['room'],peak=float(abs(change).max()),hash=hashlib.sha256(b[:,13:17].tobytes()).hexdigest())
  return c,b,y,m
 raise RuntimeError(i)
def generate(i):
 f=folder/f'{i}.npz'
 if f.exists():return
 c,b,y,m=transfer(i)
 np.savez(folder/f'tmp{i}.npz',c=json.dumps(c,default=lambda x:x.item()),a=b,y=y,meta=json.dumps(m))
 (folder/f'tmp{i}.npz').replace(f)
def fetch(i):
 with np.load(folder/f'{i}.npz') as z:return json.loads(str(z['c'])),z['a'],z['y'],json.loads(str(z['meta']))
samples=np.random.default_rng(20261222).choice(4096,16,replace=False).tolist()
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(4) as ex:
  for n,_ in enumerate(ex.map(generate,samples+[i for i in range(4096) if i not in samples],chunksize=4)):
   if n%128==127 or n==15:print(n+1,flush=True)
