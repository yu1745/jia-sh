"""Motion-disjoint expansion from the losslessly packed VMD rendering bank."""
from knee_data import H,P,jobs,json,np,time
from pathlib import Path
import collections,sys
D=P/'large';D.mkdir(exist_ok=True)
L=H/'large';L.mkdir(exist_ok=True)
S=P.parent/'sixh'
def plan():
    from render_set import cam,truth,forward_bend
    split={r['id']:r for r in json.loads((H.parent/'lexicon/split.json').read_text())}
    src={r['id']:r for r in json.loads((H.parent/'sixh/sources.json').read_text())}
    held={s['hash'] for s in split.values() if s['role']!='train'}
    seen=collections.defaultdict(set)
    for c in jobs:
        if c['role']=='train':seen[c['id']].add(c['start'])
    old=sum(map(len,seen.values()))
    rng=np.random.default_rng(1526)
    plans=[]
    for part in ('train','extra','diverse','travel'):
        for path in sorted((S/part).glob('s???.json')):
            shard=int(path.stem[1:])
            if not (S/'packed'/f'{part}{shard:03}.lz4').exists():continue
            for j,c in enumerate(json.loads(path.read_text())['jobs']):
                k=c['id']
                if k not in split or split[k]['role']!='train' or src[k]['role']!='train' or split[k]['hash'] in held:continue
                if c.get('cut') is not None or int(c['wear'])==10:continue
                if abs(c['aim']-c['height'])>.24:continue
                plans.append(dict(part=part,shard=shard,j=j,**{f:c[f] for f in ('id','start','wear','theta','fov','distance','height','aim','offset','delta')}))
    rng.shuffle(plans)
    out=[]
    for radius in (90,60,30,1):
        for c in plans:
            if len(out)==20000-old:break
            k=c['id'];start=c['start']
            if any(abs(s-start)<radius for s in seen[k]):continue
            seen[k].add(start);out.append(c)
        print('min start spacing',radius,len(out),flush=True)
        if len(out)==20000-old:break
    assert sum(map(len,seen.values()))==20000
    rng.shuffle(out)
    # Keep disk reads local, but mix sources in each portion of the training run.
    byfile=collections.defaultdict(list)
    for c in out:byfile[c['part'],c['shard']].append(c)
    out=[c for g in byfile.values() for c in g]
    byid=collections.defaultdict(list)
    for i,c in enumerate(out):byid[c['id']].append((i,c))
    labels=np.empty((len(out),25,13),'f')
    for k,items in byid.items():
        a=np.fromfile(S/f'motion/{k}.raw','f').reshape(-1,87)
        j=np.fromfile(S/f'motion/{k}.bin','f').reshape(-1,17,3)
        r=truth(src[k],a);lean=forward_bend(j)
        for i,c in items:
            start=c['start'];idx=np.arange(start,start+100,4);C=cam(c['theta'])
            # Same gravity-aligned semantic frame as render_set; camera tilt is an image augmentation.
            p=(a[idx,10:13]-a[start,10:13])@C.T*.105
            labels[i]=np.c_[p,(C@r[idx]).reshape(-1,9),lean[idx]]
            rig=j[start:start+100]
            hip=rig[:,11:13,1].mean(1);knee=rig[:,13:15,1]
            thigh=rig[:,11:13]-rig[:,13:15];shin=rig[:,13:15]-rig[:,15:17]
            cos=(thigh*shin).sum(-1)/(np.linalg.norm(thigh,axis=2)*np.linalg.norm(shin,axis=2)).clip(1e-8)
            low=(hip<.725)|((hip-knee.mean(1))<.245)|((hip-rig[:,15:17,1].min(1))<.59)|(cos<=np.cos(np.deg2rad(50))).all(axis=1)
            c['low']=bool(low.any())
            q=(rig[:,13:15]-c['delta'])@C.T
            z=q[:,:,2]+c['distance'];y=q[:,:,1]-c['height']
            angle=np.arctan2(c['aim']-c['height'],c['distance'])
            sy=(y*np.cos(angle)-z*np.sin(angle))/(z*np.cos(angle)+y*np.sin(angle))
            c['knee']=float((96-96*sy/np.tan(np.deg2rad(c['fov']/2))).max())
    assert np.isfinite(labels[:,:,:12]).all()
    np.save(D/'truth.npy',labels)
    (L/'plan.json').write_text(json.dumps(out))
    print(len(out),len(byid),old,sum(not c['low'] for c in out),collections.Counter(c['part'] for c in out))
if __name__=='__main__':plan()
