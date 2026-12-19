"""Counter-addressed motion scores, independent clocks and support-constrained synthesis."""
import itertools,json,hashlib,copy
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from scipy.spatial.transform import Rotation,Slerp
from scipy.interpolate import PchipInterpolator
from natural import scale_rig,g
from rig import Rig
from audit_scores import landmarks
import primitive_steps as feet
import primitive_arms as arms
from primitive_check import inspect

FPS=30
BODIES=('01','03','05','07','08','09')
TEST_BODIES=('02','04')
WORLD=np.array([.105,.105,-.105])
FLIP=np.array([-1,-1,1,1])
# Each scalar track uses signed controls, except descent, which is positive down.
LIMITS=dict(descent=.38,shift=.098,roll=23.,twist=30.,pitch=38.,lean=20.,chest=27.,nod=18.,look=33.)
OSC=('sine','accent','sustain','reverse','sweep','echo','accelerate','still')
BANK={'steps':feet.OPS,'L':arms.OPS,'R':arms.OPS,**{k:OSC for k in LIMITS}}
def rand(*keys):
 raw=hashlib.blake2b(json.dumps(keys,separators=(',',':')).encode(),digest_size=16).digest()
 return np.random.default_rng(int.from_bytes(raw,'little'))
def event(op,start,end,*,strength=1.,direction=1,cycles=1,seed=0,**params):
 return dict(op=op,start=int(start),end=int(end),strength=float(strength),direction=int(direction),
             cycles=int(cycles),seed=int(seed),**params)
def timeline(track,n,r,beat):
 # An event boundary belongs to its own body part, never to the video encoder.
 t=0;events=[]
 while t<n:
  length=max(34,int(beat*r.choice([2,3,4,6,8])*r.uniform(.82,1.22)))
  end=n if n-t-length<34 else t+length
  op=str(r.choice(BANK[track]))
  if track in LIMITS and r.random()<(.07 if track=='roll' else .23):op='still'
  if track=='steps' and r.random()<.19:op='stand'
  cycles=2 if end-t>=70 and r.random()<.42 else 1
  events.append(event(op,t,end,strength=r.uniform(.35,1),direction=r.choice([-1,1]),
                      cycles=cycles,seed=r.integers(2**31)))
  t=end
 return events

def score(seed,index,frames=240,attempt=0,forces=None):
 if frames<34:raise ValueError('Need at least 34 frames')
 master=(int(seed),int(index),int(attempt))
 bpm=float(rand(*master,'tempo').uniform(72,152))
 tracks={k:timeline(k,frames,rand(*master,k),1800/bpm) for k in BANK}
 # A common rhythm can link selected body parts while the other clocks stay free.
 r=rand(*master,'ensemble')
 arm_mode=str(r.choice(['parallel','alternating','free','free','one_rest']))
 if arm_mode in ('parallel','alternating'):
  tracks['R']=copy.deepcopy(tracks['L'])
  if arm_mode=='alternating':
   for e in tracks['R']:e['direction']*=-1
 if arm_mode=='one_rest':tracks[str(r.choice(['L','R']))]=[event('rest',0,frames)]
 density=float(r.uniform(.38,.93))
 for k in LIMITS:
  if k!='roll' and r.random()>density:tracks[k]=[event('still',0,frames)]
 for source,target in [('roll','shift'),('roll','lean'),('twist','chest'),('pitch','nod')]:
  if r.random()<.30:
   tracks[target]=copy.deepcopy(tracks[source])
   d=r.choice([-1,1])
   for e in tracks[target]:
    e['direction']*=int(d)
    e['strength']*=float(r.uniform(.4,.96))
 for k,ops in (forces or {}).items():
  if k not in BANK:raise ValueError(k)
  if isinstance(ops,str):ops=[event(ops,0,frames)]
  tracks[k]=ops
 return dict(version=1,seed=int(seed),index=int(index),attempt=int(attempt),fps=FPS,frames=frames,bpm=bpm,tracks=tracks,layers=[])

def validate(plan):
 n=plan['frames']
 if plan['version']!=1 or plan['fps']!=FPS or set(plan['tracks'])!=set(BANK):raise ValueError('Unexpected score format')
 for k,events in plan['tracks'].items():
  cursor=0
  for e in events:
   length=e['end']-e['start']
   if e['start']!=cursor or e['end']>n or e['cycles'] not in (1,2) or length<32*e['cycles']:
    raise ValueError(f'Invalid timeline on {k} at {cursor}')
   if not (0<=e['strength']<=1 and e['direction'] in (-1,1)):raise ValueError(e)
   if e['op'] not in BANK[k]:
    if e['op']!='curve' or k not in LIMITS:raise ValueError((k,e['op']))
    a=np.asarray(e['points'],float)
    if a.ndim!=1 or len(a)<2 or not (np.abs(a)<=1).all():raise ValueError('Bad curve knots')
   cursor=e['end']
  if cursor!=n:raise ValueError(f'Incomplete {k}')

def motion_curve(track,events):
 chunks=[]
 for e in events:
  n=e['end']-e['start'];u=(np.arange(n)+.5)/n
  a=2*np.pi*e['cycles']*u
  op=e['op']
  if op=='curve':
   pts=e['points']
   signal=PchipInterpolator(np.linspace(0,1,len(pts)),pts)(u)
  elif op=='still':signal=np.zeros(n)
  elif op=='sustain':signal=np.ones(n)
  elif op=='accent':signal=np.tanh(1.75*np.sin(a))/.942
  elif op=='sine':signal=np.sin(a)
  elif op=='reverse':signal=np.cos(a)
  elif op=='echo':signal=.73*np.sin(a)+.27*np.sin(2*a)
  elif op=='sweep':signal=np.sin(np.pi*u)
  elif op=='accelerate':signal=np.sin(a*(.45+.55*u))
  else:raise ValueError(op)
  if track=='descent' and op not in ('still','sweep','sustain','curve'):
   signal=(1-np.cos(a))*.5 if op=='sine' else (1+signal*e['direction'])*.5
  elif track!='descent':signal=signal*e['direction']
  chunks.append(e['strength']*signal)
 v=np.concatenate(chunks)
 if track=='descent':v=v.clip(0,1)
 # Bound speed even for user-provided key curves.
 cap={'roll':4.4,'twist':5.8,'descent':.032,'shift':.018,'pitch':4.6}.get(track,5.)
 v=gaussian_filter1d(v*LIMITS[track],2.65)
 for i in range(1,len(v)):v[i]=v[i-1]+max(-cap,min(cap,v[i]-v[i-1]))
 return gaussian_filter1d(v,.85)

def support_limit(z,rig):
 # Both ankles are constraints. Lower the root only where a foot would be unreachable.
 root=z[:,10:13]*WORLD
 pelvis=Rotation.from_quat(z[:,13:17]*FLIP).as_matrix()
 o=rig.orig;cap=[]
 for side,col in [('L',53),('R',80)]:
  hip,calf,ankle=[o[side+k] for k in ('Thigh','Calf','Foot')]
  L=np.linalg.norm(hip-calf)+np.linalg.norm(calf-ankle)
  joint=o['Pelvis']+pelvis@(hip-o['Pelvis'])
  target=ankle+z[:,col:col+3]*WORLD
  offset=target-joint
  horizontal=((offset[:,[0,2]]-root[:,[0,2]])**2).sum(1)
  cap.append(offset[:,1]+np.sqrt(np.maximum(0,(L*.993)**2-horizontal)))
 high=np.minimum(*cap)
 v=np.minimum(root[:,1],high)
 # Nearby constraints anticipate direction changes instead of moving a planted foot.
 smoothed=gaussian_filter1d(minimum_filter1d(v,3),1.25)
 z[:,11]=np.minimum(smoothed,high)/.105
 return float(np.max(root[:,1]-.105*z[:,11]))

JOINTS=dict(pelvis=13,spine=17,chest=21,neck=25,head=29,
            L_shoulder=33,L_arm=37,L_elbow=41,L_wrist=45,R_shoulder=60,R_arm=64,R_elbow=68,R_wrist=72)
def overlay_keys(z,layers):
 # Local rotation keyframes, e.g. a gesture extracted from motion capture.
 # Compose on SO(3), with a smooth fade at both edges of an overlay.
 for layer in layers:
  k=JOINTS[layer['joint']]
  knots=np.asarray(layer['keys'],float)
  if knots.ndim!=2 or knots.shape[1]!=4 or len(knots)<2 or not np.isfinite(knots).all():
   raise ValueError('Expected [frame,x_deg,y_deg,z_deg] keyframes')
  t=knots[:,0]
  if np.any(np.diff(t)<=0) or t[0]<0 or t[-1]>=len(z):raise ValueError('Invalid keyframe times')
  ids=np.arange(int(np.ceil(t[0])),int(t[-1])+1)
  rotations=Slerp(t,Rotation.from_euler('XYZ',knots[:,1:],degrees=True))(ids)
  w=np.clip(np.minimum(ids-t[0],t[-1]-ids)/max(1,layer.get('fade',5)),0,1)
  v=rotations.as_rotvec()*(w*w*(3-2*w)*layer.get('weight',1.))[:,None]
  a=Rotation.from_quat(z[ids,k:k+4]*FLIP)
  z[ids,k:k+4]=(a*Rotation.from_rotvec(v)).as_quat()*FLIP

def compile_score(plan,rig,sign=1):
 validate(plan)
 if sign not in (-1,1):raise ValueError('roll direction')
 n=plan['frames'];tr=plan['tracks']
 z=np.zeros((n,87),'f')
 channels=[13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83]
 for col in channels:z[:,col+3]=1
 heading=feet.apply(z,rig,tr['steps'])
 for side in 'LR':arms.apply(z,rig,side,tr[side])
 u={k:motion_curve(k,tr[k]) for k in LIMITS}
 # Keep knee flexion and planted feet compatible in single support.
 lift=np.maximum(z[:,54],z[:,81])*.105
 standing=np.clip(1.-lift/.055,0,1)
 turn=np.deg2rad(heading)
 lateral=(.42+.58*standing)*u['shift']
 depth=u['descent']*(.50+.50*standing)
 pitch=np.clip(u['pitch']+depth*28,-16,48)
 # A forward trunk angle moves the hips back, relative to the facing direction.
 back=-.10*np.sin(np.deg2rad(pitch))-.12*depth
 z[:,10]+=(lateral*np.cos(turn)+back*np.sin(turn))/.105
 z[:,12]-=(-lateral*np.sin(turn)+back*np.cos(turn))/.105
 z[:,11]=np.maximum(z[:,11]*.105-depth,-.50)/.105
 def put(col,*angles):
  z[:,col:col+4]=Rotation.from_euler('YXZ',np.column_stack(angles),degrees=True).as_quat()*FLIP
 zero=np.zeros(n)
 tilt=sign*u['roll']
 put(13,heading+u['twist'],zero,tilt)
 chest=np.clip(u['chest']-u['twist'],-42,42)
 lean=np.clip(u['lean']-tilt,-31,31)+tilt
 put(17,heading+u['twist']+.57*chest,pitch*.78,.7*lean)
 put(21,.43*chest,pitch*.22,.30*lean)
 put(25,.65*u['look'],u['nod']-.37*pitch,-.23*lean)
 put(29,.35*u['look'],zero,zero)
 overlay_keys(z,plan.get('layers',[]))
 # The IK solver expects knee reference frames relative to the actual pelvis.
 pelvis=Rotation.from_quat(z[:,13:17]*FLIP)
 for col in (49,76):
  z[:,col:col+4]=(pelvis.inv()*Rotation.from_quat(z[:,col:col+4]*FLIP)).as_quat()*FLIP
 correction=support_limit(z,rig)
 assert np.isfinite(z).all()
 return z,correction

@lru_cache(maxsize=10)
def skeleton(body):return Rig(g.root/'work/rocket'/f'{body}.glb')
def appearance(seed,index,heldout=False):
 r=rand(seed,index,'appearance')
 body=str(r.choice(TEST_BODIES if heldout else BODIES))
 factors=r.uniform([.91,.94,.9],[1.09,1.06,1.10]).tolist()
 return dict(body=body,factors=factors,theta=float(r.uniform(-np.pi,np.pi)),
             distance=float(r.uniform(3.42,3.98)),room=int(r.integers(2**30)))
def measure(rig,z):
 # These are observations of the solved motion, not the commands before constraints.
 q=landmarks(rig,z)
 mat=rig.matrices(z).transpose(0,1,3,2)
 def point(k):
  M=mat[:,next(v for j,v in rig.joint_ids.items() if rig.names[j]==k)]
  return M[:,:3,:3]@rig.orig[k]+M[:,:3,3]
 def axis(k):
  v=point('L'+k)-point('R'+k)
  return np.degrees(np.arctan2(v[:,1],np.hypot(v[:,0],v[:,2])))
 return dict(roll=axis('Thigh'),shoulder_roll=axis('UpperArm'),knee=q['knee'],pitch=q['pitch'],
             twist=q['twist'],pelvis=point('Pelvis'),hands=np.stack([point(s+'Hand') for s in 'LR'],1),
             feet=np.stack([point(s+'Foot') for s in 'LR'],1))

def generate(seed,index,frames=240,heldout=False,forces=None,paired=False,tries=32,rejects=None,mode=None):
 if mode in ('coverage','uniform_bank'):
  if paired or forces:raise ValueError('Selected banks already specify all three tracks')
  from dance_bank import generate as choose_dance
  return choose_dance(seed,index,frames,mode,heldout,tries,rejects)
 if mode in ('odottemita','kpop','fusion'):
  if paired:raise ValueError('Dance scores are multi-track single samples')
  from dance_score import generate as choreography
  return choreography(seed,index,frames,mode,heldout,tries,rejects,forces=forces)
 if mode is not None:
  if forces or paired:raise ValueError('Track forces and roll pairs are for version 1 scores only')
  from primitive_v2 import generate as compose
  return compose(seed,index,frames,mode,heldout,tries,rejects)
 appearance_cfg=appearance(seed,index,heldout)
 rig,_=scale_rig(skeleton(appearance_cfg['body']),*appearance_cfg['factors'])
 for attempt in range(tries):
  plan=score(seed,index,frames,attempt,forces)
  rows=[];checks=[]
  for sign in ([1,-1] if paired else [1]):
   z,correction=compile_score(plan,rig,sign)
   qa=inspect(z,rig)
   qa['reach_correction_m']=correction
   if not qa['ok'] or correction>.15:
    if rejects is not None:rejects.extend(qa['reasons'] or ['reach_correction'])
    break
   rows.append(z);checks.append(qa)
  else:
   return dict(plan=plan,appearance=appearance_cfg,quality=checks,motion=np.stack(rows),
               labels=[measure(rig,z) for z in rows])
 raise RuntimeError(f'No admissible combination for seed={seed}, index={index} within {tries} attempts')

def stream(seed,start=0,workers=1,rank=0,**kwargs):
 """An unbounded lazy stream. Worker shards are deterministic and disjoint."""
 if workers<1 or rank<0 or rank>=workers or start<0:raise ValueError('invalid shard')
 for i in itertools.count(start+rank,workers):
  yield generate(seed,i,**kwargs)
