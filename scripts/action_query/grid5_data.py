"""Grid5 labels from final rendered motion. All real clips are inference-only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from dance_batch_plan import ROOT, OUT, SIZES, ACTORS, read, atomic, digest, location, action_cache
import numpy as np
from pathlib import Path
import io, hashlib, time
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d
from primitive_stream import skeleton,scale_rig,FLIP
from natural import calibrate
from audit_scores import landmarks
from functools import lru_cache

SAVE=OUT.parent/'grid5'
SAVE.mkdir(exist_ok=True,parents=True)
STORE=action_cache('dance_grid5_v1')
STORE.mkdir(exist_ok=True,parents=True)
NAMES=('pitch','yaw','roll','squat','arm','trunk')
def wrap(y):return (y+180)%360-180

def angles(z,theta):
    # The rig applies Pelvis as an absolute rotation in a Y-up world.
    # Measure the forward vector, not the hip baseline foreshortened by roll.
    f=Rotation.from_quat(z[:,13:17]*FLIP).as_matrix()[:,:,2]
    return np.rad2deg(np.arctan2(-f[:,1],np.hypot(f[:,0],f[:,2]))),wrap(np.rad2deg(np.arctan2(f[:,0],f[:,2])-theta))

def arm_arc(arms):
    # Diameter of the shoulder-relative upper-arm arc in a centered 20-frame window.
    u=arms/np.maximum(np.linalg.norm(arms,axis=2,keepdims=True),1e-8)
    pad=np.pad(u,((9,10),(0,0),(0,0)),mode='edge')
    best=np.ones((len(u),2))
    from scipy.ndimage import minimum_filter1d
    for lag in range(1,20):
        cos=(pad[:-lag]*pad[lag:]).sum(-1)
        n=20-lag
        best=np.minimum(best,minimum_filter1d(cos,n,axis=0)[n//2:n//2+len(u)])
    return np.clip(np.rad2deg(np.arccos(best.clip(-1,1))).mean(-1)/74,0,1)

def targets(cfg,z,data):
    r,_=scale_rig(skeleton(cfg['body']),*cfg['factors'])
    _,L,ref=calibrate(r)
    q=landmarks(r,z)
    pitch,yaw=angles(z,cfg['theta'])
    np.testing.assert_allclose(q['knee'],data['knee'],atol=.003)
    clip=lambda a:a.clip(0,1)
    def norm(k):return clip((q[k]-ref[k][0])/(ref[k][1]-ref[k][0]))
    flex=q['knee'] # smaller bilateral knee flexion
    support=clip(1-q['gap']/(.08*L))
    weighted=(.65*norm('knee')+.25*norm('thigh')+.10*norm('height'))*(.9+.1*support)
    gate=clip((flex-35)/45)
    deep=clip((flex-70)/25)
    squat=clip((weighted*gate*np.maximum(.4+.6*support,deep)-.14)/.86)
    squat[np.asarray(data['air'])|np.asarray(data['support'])[:,2:].any(1)]=0
    y=np.stack([pitch,yaw,data['roll'],squat,arm_arc(q['arms']),q['pitch']],-1).astype('f')
    assert y.shape==(240,6) and np.isfinite(y).all()
    return y

def base(job):
    desc=read(location(job,'score'))
    assert desc['job']==job and desc['quality'][0]['ok'] and not desc['quality'][0]['warnings']
    with np.load(location(job,'motion')) as a,np.load(location(job,'features')) as f:
        z=a['motion'][0]
        assert hashlib.sha256(z.tobytes()).hexdigest()==desc['motion_hash']==str(f['motion_hash'])
        assert job['body']==str(f['body']) and job['body'] in ACTORS[job['split']]
        y=targets(desc['appearance'],z,a)
        np.testing.assert_allclose(y[:,2],25*f['y'],atol=.001)
        return y

def summary(y):
    d={}
    for k,t in zip(NAMES,y.transpose(2,0,1)):
        d[k]=np.round(np.percentile(t,[0,5,50,95,100]),3).tolist()
    d['rates']={k:round(float(c.mean()),4) for k,c in (
        ('pitch_minus',y[:,:,0]<-6),('pitch_plus',y[:,:,0]>6),('squat',y[:,:,3]>.5),('arm',y[:,:,4]>.5))}
    return d

def labels(split):
    plan=read(OUT/'plan.json')
    path=STORE/f'labels_{split}.npz'
    if path.exists():
        with np.load(io.BytesIO(path.read_bytes())) as a:
            assert str(a['plan'])==digest(plan) and len(a['y'])==SIZES[split]
            return a['y']
    start=time.monotonic()
    rows=[]
    for i,job in enumerate(plan['jobs'][split]):
        assert job['i']==i
        rows.append(base(job))
        if (i+1)%512==0:print(split,i+1,round(time.monotonic()-start,1),flush=True)
    y=np.stack(rows)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,plan=digest(plan),names=NAMES,y=y)
    tmp.replace(path)
    return y

if __name__=='__main__':
    for s in ('dev','train','test'):
        report=summary(labels(s))
        print(s,report,flush=True)
        atomic(SAVE/f'labels_{s}.json',report)
