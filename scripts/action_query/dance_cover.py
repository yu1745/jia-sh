"""Choose a fixed-size dance bank by matching training motions, then evaluate once."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,subprocess
from pathlib import Path
import numpy as np
from dance_matrix import SEED, OUT, dance
from dance_compare import references, descriptors, compare, GROUPS, NAMES, cdist

def measure_cells(part):
    records=json.loads((OUT/'cells.json').read_text('utf8'))
    rig=dance.skeleton('01')
    keys=[];stats=[]
    for cell in records[part::3]:
        if cell['attempt'] is None:continue
        i=cell['index']
        forces=dict(zip(('steps','torso','arms'),cell['ops']))
        plan=dance.score(SEED,i,'fusion',bpm=120,eights=1,forces=forces,attempt=cell['attempt'])
        cfg=dict(dance.appearance(SEED,i),body='01',factors=[1.,1.,1.])
        row=dance.compile_plan(plan,cfg,False)
        if not row['quality'][0]['ok'] or row['quality'][0]['warnings']:continue
        keys.append(i)
        stats.append(descriptors(row['motion'][0],rig))
    features=np.asarray(stats)
    assert np.isfinite(features).all()
    np.savez(OUT/f'candidate{part}.npz',keys=keys,features=features)
    print('complete',part,len(keys),flush=True)

def candidates(rebuild=False):
    if rebuild or not all((OUT/f'candidate{i}.npz').exists() for i in range(3)):
        jobs=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--part',str(i)],
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) for i in range(3)]
        codes=[p.wait() for p in jobs]
        if any(codes):raise RuntimeError(codes)
    blocks=[np.load(OUT/f'candidate{i}.npz') for i in range(3)]
    ids=np.concatenate([b['keys'] for b in blocks])
    features=np.concatenate([b['features'] for b in blocks])
    order=np.argsort(ids)
    assert len(set(ids))==len(ids)
    return ids[order],features[order]

def choose(train,pool,count):
    # Maximize the improvement to the nearest match, sharing weight equally
    # across styles, then source files, then individual windows of each file.
    matrices=[];weights=[]
    for name,(ref,ids) in train.items():
        _,idx,sizes=np.unique(ids,return_counts=True,return_inverse=True)
        weights_i=1./(len(train)*len(sizes)*sizes[idx])
        floors=[v for g in GROUPS.values() for v in g.values()]
        scale=np.maximum(floors,np.percentile(ref,90,axis=0)-np.percentile(ref,10,axis=0))
        for sub,keys in [('joint',NAMES),*GROUPS.items()]:
            cols=[NAMES.index(k) for k in keys]
            d=cdist((pool/scale)[:,cols],(ref/scale)[:,cols])/np.sqrt(len(cols))
            matrices.append(d.astype('float32'))
            weights.append(weights_i*(.5 if sub=='joint' else 1/6))
    cost=np.concatenate(matrices,axis=1)
    w=np.concatenate(weights).astype('float32')
    assert abs(w.sum()-1)<.00001
    nearest=cost.max(axis=0)
    chosen=[]
    for _ in range(count):
        benefit=np.zeros(len(pool))
        for a in range(0,len(pool),384):
            change=np.maximum(0,nearest-cost[a:a+384])
            benefit[a:a+384]=change@w
        benefit[chosen]=-np.inf
        pick=int(np.argmax(benefit))
        assert benefit[pick]>0
        nearest=np.minimum(nearest,cost[pick])
        chosen.append(pick)
    return chosen

def build(rebuild=False,count=128,dev=False):
    keys,pool=candidates(rebuild)
    train={name:(r,ids) for name,r,ids,_ in references()}
    sel=choose(train,pool,count)
    random=np.random.default_rng(128567).choice(len(keys),count,replace=False)
    pack=dict(seed=SEED,pool=len(keys),count=count,selected=keys[sel].tolist(),random=keys[random].tolist())
    # Freeze all choices before the separate validation split is accessed.
    (OUT/'cover_bank.json').write_text(json.dumps(pack,indent=2),'utf8')
    data=dict(train)
    if dev:
        for name,r,ids,_ in references(True):
            assert not set(ids)&set().union(*(set(d[1]) for d in train.values()))
            data[name]=(r,ids)
    report={}
    for name,(ref,ids) in data.items():
        scale=train['kpop' if name=='kpop_dev' else name][0]
        results=compare(ref,ids,{'v2':pool[random],'dance':pool[sel]},scale)
        scores={g:dict(random=v['v2'],coverage=v['dance'],closer=v['closer_fraction'])
                for g,v in results['metrics'].items()}
        report[name]=scores
        print(name,scores,flush=True)
    (OUT/'cover_result.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')

def controls(repeats=32):
    """Keep the previously selected scores fixed. Vary only the random controls."""
    bank=json.loads((OUT/'cover_bank.json').read_text('utf8'))
    keys,pool=candidates()
    idx=np.searchsorted(keys,bank['selected'])
    assert bank['pool']==len(keys) and list(keys[idx])==bank['selected']
    calibration=next(r for name,r,*_ in references() if name=='kpop')
    name,dev,ids,_=next(references(True))
    control={k:[] for k in (*GROUPS,'joint')}
    seed=176821
    for i in range(repeats):
        rng=np.random.default_rng(seed+i)
        rand=pool[rng.choice(len(keys),bank['count'],replace=False)]
        metrics=compare(dev,ids,dict(v2=rand,dance=pool[idx]),calibration)['metrics']
        for g in control:control[g].append(metrics[g]['v2'])
    out={}
    for g,x in control.items():
        value=metrics[g]['dance']
        out[g]=dict(selected=value,p10_p50_p90=np.percentile(x,[10,50,90]).tolist(),
                    beats=int(np.sum(value<np.asarray(x))))
    report=dict(group=name,seed=seed,repeats=repeats,results=out)
    (OUT/'cover_controls.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
    print(report)

if __name__=='__main__':
    if '--controls' in sys.argv:controls()
    elif len(sys.argv)==3 and sys.argv[1]=='--part':measure_cells(int(sys.argv[2]))
    else:build('--rebuild' in sys.argv,dev='--dev' in sys.argv)
