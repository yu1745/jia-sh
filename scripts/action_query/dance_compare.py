"""Compare 4 s motion envelopes to training references and optional validation files."""
from primitive_stream import g,skeleton
import primitive_v2 as v2
import primitive_contacts as gate
import dance_score as dance
import numpy as np
from scipy.spatial.distance import cdist
from collections import Counter
import json

OUT=g.out.parent/'dance'
SEED=64105
# Floors on reference P90-P10, in natural units, avoid divisors close to zero.
GROUPS={
    'torso':{'hip_tilt_deg':5,'tilt_speed_deg_s':18,'trunk_pitch_deg':7,'chest_hip_deg':7,
             'shoulder_hip_tilt_deg':5,'turn_deg':45,'pelvis_span_m':.16},
    'arms':{'hand_high_m':.12,'hand_low_m':.12,'hand_apart_m':.16,'hand_speed_m_s':.35,
            'hand_height_diff_m':.15,'hand_near_hip':.15},
    'legs':{'knee_flex_deg':16,'knee_asymmetry_deg':14,'foot_apart_m':.12,'foot_rise_m':.07,
            'foot_speed_m_s':.28,'pelvis_drop_m':.08}}
NAMES=[k for group in GROUPS.values() for k in group]

def descriptors(z,rig,filter_source=False):
    p,axes=gate._points(z,rig)
    def pair(k):return np.stack([p[s+k] for s in 'LR'],1)
    def norm(a):return np.linalg.norm(a,axis=-1)
    def high(a):return float(np.percentile(a,90))
    def low(a):return float(np.percentile(a,10))
    def speed(a):return high(norm(a[4:]-a[:-4])*7.5)
    def span(a):return high(a)-low(a)
    def angle(x):return np.degrees(np.arctan2(x[:,1],norm(x[:,[0,2]])))
    hip,knee,foot,shoulder,hand=map(pair,['Thigh','Calf','Foot','UpperArm','Hand'])
    pelvis=p['Pelvis']
    if filter_source:
        ankle=np.stack([rig.orig[s+'Foot']+z[:,k:k+3]*dance.WORLD
                        for s,k in [('L',53),('R',80)]],1)
        if high(norm(foot-ankle))>.16:return 'leg_reach'
        if high(norm(np.diff(pelvis,axis=0)))>.13 or np.max(norm(np.diff(pelvis,axis=0)))>.39:return 'root_jump'
        if low(pelvis[:,1])<.27 or high(pelvis[:,1])>1.31:return 'root_height'
        if max(speed(hand),speed(foot))<.24:return 'still'
    roll=angle(hip[:,0]-hip[:,1])
    lean=angle(shoulder[:,0]-shoulder[:,1])
    forward=axes[:,0,:,2].copy()
    forward[:,1]=0.
    forward/=np.maximum(norm(forward)[:,None],1.e-6)
    ray=shoulder.mean(1)-pelvis
    pitch=np.degrees(np.arctan2((forward*ray).sum(1),ray[:,1]))
    yaw=np.unwrap(np.arctan2(forward[:,0],forward[:,2]))
    chest_yaw=np.arctan2(axes[:,1,0,2],axes[:,1,2,2])
    relative=np.degrees(np.angle(np.exp(1j*(chest_yaw-yaw))))
    a=knee-hip;b=foot-knee
    bend=np.degrees(np.arccos(((a*b).sum(-1)/(norm(a)*norm(b))).clip(-1,1)))
    # Local wrist speed removes gross translation and actor yaw.
    local=(hand-shoulder)@axes[:,1]
    near=norm(hand-pelvis[:,None])<.24
    return np.array([high(abs(roll)),high(abs(roll[4:]-roll[:-4]))*7.5,high(abs(pitch)),
        high(abs(relative)),high(abs(lean-roll)),span(np.degrees(yaw)),
        np.hypot(span(pelvis[:,0]),span(pelvis[:,2])),
        high((hand-shoulder)[:,:,1]),low((hand-shoulder)[:,:,1]),high(norm(hand[:,0]-hand[:,1])),
        speed(local),high(abs(hand[:,0,1]-hand[:,1,1])),near.any(1).mean(),
        high(bend),high(abs(bend[:,0]-bend[:,1])),high(norm(foot[:,0]-foot[:,1])),
        high(abs(foot[:,0,1]-foot[:,1,1])),speed(foot),span(pelvis[:,1])])

def references(dev=False):
    manifest=json.loads((g.root/'data/manifests/motions.json').read_text('utf8'))
    rig=skeleton('01')
    sources=[('kpop_dev','kpop')] if dev else [('odottemita','otaku'),('kpop','newkpop')]
    for style,key in sources:
        bad=Counter();stats=[];ids=[]
        for m in manifest:
            if m['role']!=('dev' if dev else 'train') or m['path'].split('/')[0]!=key:continue
            f=g.root/f"work/sixh/motion/{m['id']}.raw"
            if not f.exists() or f.stat().st_size<120*348:
                bad['missing_or_short']+=1;continue
            z=np.memmap(f,mode='r',dtype='f').reshape(-1,87)
            for start in np.linspace(0,len(z)-120,min(4,len(z)//120),dtype=int):
                # Pick the center of each equal-duration section for long files.
                if len(z)>=600:start=int(60+start*(len(z)-240)/(len(z)-120))
                try:feature=descriptors(z[start:start+120],rig,True)
                except (ValueError,FloatingPointError):feature='invalid'
                if isinstance(feature,str):bad[feature]+=1;continue
                if not np.isfinite(feature).all():bad['invalid']+=1;continue
                stats.append(feature);ids.append(m['id'])
        yield style,np.array(stats),np.array(ids),dict(bad)

def compare(ref,ids,models,calibration=None):
    # Equal weight per source motion. No matching between training and test files.
    floors=np.array([v for group in GROUPS.values() for v in group.values()])
    data=ref if calibration is None else calibration
    scale=np.maximum(floors,np.percentile(data,90,axis=0)-np.percentile(data,10,axis=0))
    metrics={}
    for group,keys in [*GROUPS.items(),('joint',NAMES)]:
        cols=[NAMES.index(k) for k in keys]
        def norm(x):return (x/scale)[:,cols]/np.sqrt(len(cols))
        scores={}
        for name,x in models.items():
            error=cdist(norm(ref),norm(x)).min(1)
            scores[name]=np.array([np.median(error[ids==i]) for i in np.unique(ids)])
        metrics[group]={k:float(np.median(v)) for k,v in scores.items()}
        metrics[group]['closer_fraction']=float(np.mean(scores['dance']<scores['v2']))
    pcts={k:{col:np.percentile(v[:,i],[10,50,90]).round(4).tolist()
             for i,col in enumerate(NAMES)} for k,v in dict(reference=ref,**models).items()}
    return dict(metrics=metrics,percentiles=pcts)

def run(count=128,dev=False):
    OUT.mkdir(exist_ok=True,parents=True)
    ref=dict()
    for style,x,ids,bad in references():
        print('references',style,len(x),len(set(ids)),bad,flush=True)
        ref[style]=(x,ids,bad)
    report={};bank={}
    for name in ['v2','odottemita','kpop','fusion']:
        rows=[];stats=[];rejects=[]
        for i in range(count):
            cfg=dict(dance.appearance(SEED,i),body='01',factors=[1.,1.,1.])
            row=(v2.generate(SEED,i,120,'dance',cfg=cfg,rejects=rejects) if name=='v2' else
                 dance.generate(SEED,i,mode=name,bpm=120,eights=1,cfg=cfg,rejects=rejects))
            stats.append(descriptors(row['motion'][0],skeleton(cfg['body'])))
            rows.append({k:row[k] for k in ('plan','appearance','quality')})
        bank[name]=np.array(stats)
        (OUT/f'comparison_{name}.json').write_text(json.dumps(rows,allow_nan=False),'utf8')
        print(name,len(stats),Counter(rejects),flush=True)
    if dev:
        for style,x,ids,bad in references(True):
            ref[style]=(x,ids,bad)
    for name,(x,ids,bad) in ref.items():
        src='kpop' if name=='kpop_dev' else name
        rpt=compare(x,ids,{'v2':bank['v2'],'dance':bank[src],'fusion':bank['fusion']},ref[src][0])
        report[name]=dict(reference_motions=len(set(ids)),windows=len(x),skipped=bad,**rpt)
        print(name,rpt['metrics'],flush=True)
    (OUT/'coverage.json').write_text(json.dumps(dict(samples=count,seed=SEED,comparison=report),
                                                indent=2,allow_nan=False),'utf8')

if __name__=='__main__':
    import sys
    run(dev='--dev' in sys.argv)
