"""Rig-consistent V5 targets and visibility diagnostics."""
from corpus import *
from rig import Rig
from contact import align_targets,ground
from rooms import STYLES,setting
sys.path.insert(0,str(O/'semantic_v4'))
from clean import score,checks,names
assert list(names)==list(lab['names'])

@lru_cache(maxsize=18)
def avatar(key):
    assert key in ROSTER or key in ('02','04')
    r=Rig(W/f'rocket/{key}.glb')
    idx={r.names[j]:i for i,j in enumerate(r.joints)}
    order=['Head']*3+['Neck','Spine2']+[s+part for part in ('UpperArm','Forearm','Hand','Thigh','Calf','Foot') for s in 'LR']
    xyz=np.array([r.orig[k] for k in order])
    xyz[1:3]+=[[.031,.076,.109],[-.031,.076,.109]]
    r.loc=np.column_stack([xyz,np.ones(17)]).astype('f')
    r.pick=np.array([idx[k] for k in order])
    return r

def poses(c,correct=True):
    r=avatar(c['wear'])
    data,sl=frames(c,90)
    if correct:data,drift=align_targets(r,data)
    mat=r.matrices(data)
    if correct:
        _,track=ground(r,mat,data)
        correction=track['correction'][sl]
        qc=[float(abs(correction).max()),float(abs(np.diff(correction)).max()),float(drift[sl].max())]
    else:qc=[]
    return np.einsum('ji,tjik->tjk',r.loc,mat[:,r.pick,:,:3]),sl,qc

def labels(j,sl,theta):
    x,h,a=score(j,theta=theta,visible=sl)
    y=np.column_stack([x,np.sin(np.radians(h)),np.cos(np.radians(h)),a])[sl].astype('f')
    assert y.shape==(240,40) and np.isfinite(y).all()
    return y

def recipe(k,start,variant=0,wear=None):
    rng=np.random.default_rng([23651,int(k),int(start),variant])
    # Draw lighting/tint from the existing training split, independent of labels.
    c=old[int(rng.integers(len(old)))]
    w=wear or str(rng.choice(ROSTER))
    seed=int(rng.integers(1<<31))
    d=raw(k)[start:start+240,10:13].mean(0)*.105
    d[1]=0
    return dict(id=int(k),start=int(start),wear=w,delta=d.tolist(),seed=seed,bgseed=seed//11,
                black=bool(rng.random()<.30),sleeve=c['sleeve'] if w in ('01','07','08') else '0',
                pants=c['pants'] if w in ('01','07','08') else '0',
                **{f:c[f] for f in ('ambient','az','key','rough','tint','light')})

def camera(c,j,angle=None):
    rng=np.random.default_rng(c['seed'])
    h=rng.uniform(.89,1.02)
    dist=rng.uniform(3.65,4.7)
    a=rng.uniform(-.43,.43) if angle is None else angle
    co,si=np.cos(a),np.sin(a)
    dep=dist-j[:,:,0]*si-j[:,:,2]*co
    if dep.min()<1.:return False
    lateral=j[:,:,0]*co-j[:,:,2]*si
    off=float((lateral.max()+lateral.min())/2)
    span=max(2.07,2.06*dist*((abs(lateral-off)+.085)/dep).max()*16/9,
             2.04*dist*((abs(j[:,:,1]-h)+.145)/dep).max())
    c.update(theta=float(a),distance=float(dist),aim=float(h),height=float(h),offset=off,
             fov=float(np.rad2deg(2*np.arctan(span/(2*dist)))))
    return True

def signals(j,y,c):
    # Project wrists and arms, requiring the candidate occluder to be closer to the lens.
    a=c['theta'];co,si=np.cos(a),np.sin(a)
    depth=c['distance']-j[:,:,0]*si-j[:,:,2]*co
    uv=np.stack([j[:,:,0]*co-j[:,:,2]*si-c['offset'],j[:,:,1]-c['height']],-1)/depth[:,:,None]
    pelvis=uv[:,11:13].mean(1)
    par=depth[:,11:13].mean(1)
    elbow=uv[:,7:9];hand=uv[:,9:11]
    cover=np.zeros(240,dtype=bool)
    for t in (0.,.25,.5,.75,1.):
        xy=((1-t)*hand+t*elbow-pelvis[:,None])*par[:,None,None]
        near=((xy/np.array([.205,.15]))**2).sum(2)<1
        ahead=((1-t)*depth[:,9:11]+t*depth[:,7:9])<par[:,None]
        cover|=(near&ahead).any(1)
    hip=abs(y[:,13])>=.35;chest=abs(y[:,7])>=.35;low=y[:,3]>=.35
    down=(j[:,9:11,1].max(1)<j[:,11:13,1].mean(1)+.14)
    up=(j[:,9:11,1].min(1)>j[:,5:7,1].mean(1))
    front=y[:,33]>=.7071;rear=y[:,33]<=-.7071
    out=dict(hip=hip,chest=chest,low=low,low_hip=low&hip,low_without_hip=low&(abs(y[:,13])<.1),
             hip_without_low=hip&(abs(y[:,3])<.1),chest_hip=hip&chest,front_hip=front&hip,rear_hip=rear&hip,
             side_hip=~front&~rear&hip,down=down,up=up,down_hip=down&hip,up_hip=up&hip,
             covered_hip=cover&hip,covered_no_hip=cover&(abs(y[:,13])<.1),
             dark_hip=hip&c['black'],dark_skirt_hip=hip&c['black']&(c['wear'] in ('11','15')))
    return {k:int(v.sum()) for k,v in out.items()}

def verify():
    worst=0.
    for i in [0,1,7,50,53,100,344,1200,1238,1303,1368]:
        c=recipes[i];j,sl,_=poses(c,False)
        rawrow=int(lab['source_rows'][i])
        with np.load(W/f'semantic_v4/rig/{rawrow}.npz') as z:
            err=abs(j-z['j']).max()
        y=labels(j,sl,c['theta'])
        d=abs(y[:,:32]-lab['labels'][i,:,:32])
        print(i,c['wear'],float(err),d.max(),d.mean(),flush=True)
        assert err<1e-5 and d.mean()<1e-4
        worst=max(worst,float(err))
    return worst
if __name__=='__main__':verify()
