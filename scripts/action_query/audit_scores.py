"""Score post-IK synthetic motion independently of the generator controls."""
from expand import g,plan,train_end,dev_end,half,np,json
from four_data import block
from rig import Rig,unit
from functools import lru_cache
import csv
dest=g.out.parent/'audit4'
dest.mkdir(exist_ok=True)
clip=lambda a:np.clip(a,0,1)
def angle(a,b):
 return np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(-1),-1,1)))
def landmarks(r,a):
 mat=r.matrices(a).transpose(0,1,3,2)
 m={r.names[j]:mat[:,k] for j,k in r.joint_ids.items()}
 def pos(k):return m[k][:,:3,:3]@r.orig[k]+m[k][:,:3,3]
 def relative(v):return (m['Spine2'][:,:3,:3].transpose(0,2,1)@v[...,None])[...,0]
 h=pos('Pelvis')
 feet=[];knees=[];thighs=[];arms=[]
 for side in 'LR':
  hip,knee,foot=[pos(side+k) for k in ('Thigh','Calf','Foot')]
  feet.append(foot[:,1]-r.orig[side+'Foot'][1])
  knees.append(angle(knee-hip,foot-knee))
  thighs.append(angle(knee-hip,np.array([0.,-1.,0.])))
  arms.append(relative(pos(side+'Forearm')-pos(side+'UpperArm')))
 # Horizontal angle between the hip line and the shoulder line.
 def yaw(k):
  v=pos('L'+k)-pos('R'+k)
  return np.arctan2(-v[:,2],v[:,0])
 delta=yaw('Thigh')-yaw('UpperArm')
 twist=np.degrees(np.arctan2(np.sin(delta),np.cos(delta)))
 # Net trunk inclination in the facing direction of the shoulders.
 trunk=pos('Neck')-h
 forward=unit(np.cross(pos('LUpperArm')-pos('RUpperArm'),[0,1,0]))
 pitch=np.degrees(np.arctan2((trunk*forward).sum(-1),trunk[:,1]))
 return dict(height=h[:,1]-np.minimum(*feet),knee=np.minimum(*knees),thigh=np.minimum(*thighs),
             gap=abs(feet[0]-feet[1]),twist=twist,pitch=pitch,arms=np.stack(arms,1))
@lru_cache(None)
def reference(body):
 r=Rig(g.root/'work/rocket'/f'{body}.glb')
 a=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[:3]
 length=np.mean([sum(np.linalg.norm(r.orig[s+b]-r.orig[s+c]) for b,c in [('Thigh','Calf'),('Calf','Foot')]) for s in 'LR'])
 a[1,11]-=.41*length/.105
 a[2,17:21]=g.Rotation.from_euler('x',45,degrees=True).as_quat()*[-1,-1,1,1]
 return r,length,landmarks(r,a)
def score(body,a,*,calibration=None):
 r,L,ref=reference(body) if calibration is None else calibration
 q=landmarks(r,a)
 def scale(k,idx=1):return clip((q[k]-ref[k][0])/(ref[k][idx]-ref[k][0]))
 depth=scale('height');knee=scale('knee');thigh=scale('thigh')
 support=clip(1-q['gap']/(.08*L))
 # Do not reward standing still for having both feet on the floor.
 squat=(.4*knee+.3*depth+.2*thigh)/.9*(.9+.1*support)
 pitch=scale('pitch',2)
 twist=(q['twist']-ref['twist'][0]).reshape(-1,20)
 arms=q['arms'].reshape(-1,20,2,3)
 arc=angle(arms[:,:,None],arms[:,None,:]).max((1,2)).mean(1)
 # Motion quantities need a span, not a single-frame posture.
 window=np.stack([clip((np.ptp(twist,axis=1)-12)/68),squat.reshape(-1,20).max(1),
                  clip(arc/74),pitch.reshape(-1,20).max(1)],1)
 frame=np.stack([twist.ravel(),squat,q['pitch']-ref['pitch'][0],pitch,depth,knee,thigh,support,q['knee'],q['thigh'],q['height']-ref['height'][0]],1)
 return window,frame.reshape(-1,20,frame.shape[1])
def inputs():
 rows=plan()
 for i in range(0,len(rows),12):
  jobs=rows[i:i+12]
  assert len(set(j['body'] for j in jobs))==1
  yield jobs[0]['body'],np.concatenate([g.motion(j) for j in jobs]),np.array([j['y'] for j in jobs]),('train' if i<train_end else 'dev' if i<dev_end else 'seen' if i<dev_end+half else 'test')
 for i in range(56):
  c,a,y=block(i)
  yield c['wear'],a,np.column_stack([y,np.zeros(12)]),('extra_train' if i<46 else 'extra_dev' if i<48 else 'extra_test')
def main():
 allrows=[];bodies=[];splits=[]
 for body,a,y,split in inputs():
  w,f=score(body,a)
  allrows.append((w,f,y));bodies.extend([body]*12);splits.extend([split]*12)
 w,f,y=[np.concatenate(x) for x in zip(*allrows)]
 assert np.isfinite(f).all() and np.isfinite(w).all()
 splits=np.array(splits)
 np.savez_compressed(dest/'labels.npz',candidate=w,frames=f,controls=y,bodies=bodies,splits=splits,
  fields=['yaw_deg','squat','pitch_deg','bend','depth','knee','thigh','support_proxy','knee_deg','thigh_deg','height_delta_m'])
 with (dest/'scores.csv').open('w',newline='') as fp:
  writer=csv.writer(fp);writer.writerow(['id','body','split',*g.names,*['new_'+n for n in g.names[:4]]])
  for i in range(len(w)):writer.writerow([i,bodies[i],splits[i],*y[i],*w[i]])
 for key in ['train','extra_train','test','extra_test']:
  sub=splits==key
  for j,name in enumerate(g.names[:4]):
   p=w[sub,j];t=y[sub,j];on=t>0
   print(key,name,'on',sum(on),'old/new',round(t[on].mean(),3),round(p[on].mean(),3),'neg',round(p[~on].mean(),3),'changed',sum((p>=.25)!=on))
 for body in sorted(set(bodies)):
  _,L,r=reference(body);print(body,round(L,3),r['knee'].round(1),r['pitch'].round(1))
if __name__=='__main__':main()
