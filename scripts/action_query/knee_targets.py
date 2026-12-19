from knee_features import d,src
from natural import calibrate,cache
from audit_scores import score,reference
from expand import g,plan,np
def frame_scores(f):
 depth,knee,thigh,support,flex=f[:,:,4:9].transpose(2,0,1)
 base=f[:,:,1]
 weighted=(.65*knee+.25*thigh+.10*depth)*(.9+.1*support)
 # flex is the LESS flexed knee. Suppress small bends and one foot in the air.
 gate=np.clip((flex-35)/45,0,1)
 bilateral=weighted*gate*(.4+.6*support)
 return np.stack([base,weighted,bilateral])
def compute(f):
 return np.clip((frame_scores(f).max(-1)-.14)/.86,0,1)
if __name__=='__main__':
 jobs=plan();refs={};rows=[]
 for i in range(0,len(jobs),12):
  body=jobs[i]['body']
  if body not in refs:refs[body]=calibrate(reference(body)[0])
  _,f=score(body,np.concatenate([g.motion(c) for c in jobs[i:i+12]]),calibration=refs[body])
  rows.append(compute(f))
 for i in range(56):
  with np.load(cache/f'{i}.npz') as data:rows.extend([compute(data['f'])]*2)
 y=np.concatenate(rows,axis=1)
 assert np.allclose(y[0],np.load(src/'targets.npy')[:,1],atol=1e-5)
 np.save(d/'targets.npy',y)
 for t in y:
  a=t[3840:].reshape(56,2,12)[:,0]
  print('neutral,step,hold',a[:,6].mean(),a[:,2:6].mean(),a[:,7].mean(),'positive',t[:2880][y[0,:2880]>.25].mean())
