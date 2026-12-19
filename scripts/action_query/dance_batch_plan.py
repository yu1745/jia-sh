"""Deterministic disjoint dance splits. The complete pairing and tempo schedule precedes rendering."""
from pathlib import Path
import hashlib,json,os,re
from action_cache_paths import action_cache,index_path
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'artifacts/action_query/dance'
RUN=os.environ.get('JIA_DANCE_RUN','dance_v3_4608')
if not re.fullmatch(r'dance_[A-Za-z0-9][A-Za-z0-9_-]{0,88}',RUN):
    raise ValueError('Use a dance_ prefixed run name without path separators.')
OUT=SRC.parent/RUN
CACHE=action_cache(RUN)
SEED=3261219
SIZES={'train':4096,'dev':256,'test':256}
ACTORS={'train':['01','03','05','07','08','09'],'dev':['02'],'test':['04']}
RESERVE=10*1024**3

def atomic(path,x):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')),'utf8')
    tmp.replace(path)

def read(file):return json.loads(file.read_text('utf8'))
def digest(s):return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def partition(rng,blocked):
    # Cover all step and torso types in both held-out groups, while withholding
    # every arm variant of an assigned step/torso pair from the other splits.
    avail=set(range(21*23))-blocked
    for _ in range(500):
        st=rng.permutation([*range(21),*rng.choice(21,2,replace=False)]).tolist()
        pairs={i+23*s for i,s in enumerate(st)}
        if not pairs<=avail:continue
        pairs.update(rng.choice(sorted(avail-pairs),9,replace=False).tolist())
        return pairs
    # Allocate one torso at a time if the blocked set is dense.
    for _ in range(500):
        pairs=set()
        missing=set(range(21))
        for t in rng.permutation(23).tolist():
            options={p//23 for p in avail if p%23==t}
            s=int(rng.choice(sorted(missing&options or options)))
            pairs.add(23*s+t);missing.discard(s)
        if len(missing)>9:continue
        for s in sorted(missing):
            pairs.add(int(rng.choice(sorted(p for p in avail if p//23==s))))
        pairs.update(rng.choice(sorted(avail-pairs),32-len(pairs),replace=False).tolist())
        return pairs
    raise RuntimeError('No valid holdout')

def style(i):
    st,t,a=i//391,i//17%23,i%17
    if (st<7 or st>=14) and t<10 and a<9:return 'odottemita'
    if st>=7 and t>=10 and a>=9:return 'kpop'
    return 'fusion'

def make():
    rng=np.random.default_rng(SEED)
    bank=read(SRC/'cover_bank.json')
    matrix=read(SRC/'matrix.json')
    best=bank['selected']
    blocked={i//17 for i in best}
    dev=partition(rng,blocked)
    test=partition(rng,blocked|dev)
    parts={'train':set(range(483))-dev-test,'dev':dev,'test':test}
    jobs={}
    assert len(best)==128 and matrix['accepted']==8211
    for split,n in SIZES.items():
        ids=[17*p+a for p in sorted(parts[split]) for a in range(17)]
        extras=[];pairs=[]
        preset=best if split=='train' else []
        if preset:
            order=rng.permutation(preset).tolist()
            pairs=[('coverage',order[i:i+2]) for i in range(0,len(order),2)]
        base=sorted(set(ids)-set(preset))
        groups={s:rng.permutation([i for i in base if style(i)==s]).tolist()
                for s in ('odottemita','kpop','fusion')}
        if split!='train':
            # 32 additional combinations go in the third phrase of fast windows.
            extras=groups['fusion'][-32:];groups['fusion']=groups['fusion'][:-32]
        else:
            # At equal sample cost keep some slower, strong hips and neutral controls.
            remain=2*n-len(ids)
            draws=[remain*3//8,remain*4//8]
            for j,(s,g) in enumerate(groups.items()):
                pool=[i for i in g if i//17%23 in (1,5,6,10,11,12,15,16,17,19,22)]
                g.extend(rng.choice(pool,draws[j] if j<2 else remain-sum(draws)).tolist())
                rng.shuffle(g)
        carry=[]
        for s,g in groups.items():
            if len(g)%2:carry.append(g.pop())
            for j in range(0,len(g),2):
                if g[j]//17==g[j+1]//17:
                    k=next((k for k in range(j+2,len(g)) if g[k]//17!=g[j]//17),None)
                    if k is not None:g[j+1],g[k]=g[k],g[j+1]
                pairs.append((s,g[j:j+2]))
        if carry:
            assert len(carry)==2
            pairs.append(('fusion',carry))
        assert len(pairs)==n
        rng.shuffle(pairs)
        split_jobs=[]
        for i,(tag,cells) in enumerate(pairs):
            k=i+sum(SIZES[h] for h in list(SIZES)[:list(SIZES).index(split)])
            lo,hi={'kpop':(80,144),'odottemita':(108,160),'fusion':(80,160),'coverage':(120,120)}[tag]
            bpm=int(rng.integers(lo,hi+1))
            if extras and tag=='fusion':
                cells.append(extras.pop())
                bpm=int(rng.integers(148,161))
            if bpm>120 and len(cells)==2:
                cells.append(int(rng.choice(groups[tag])))
            # The camera is fixed inside each clip. A cropped clip uses real scene pixels.
            bottom=int(rng.integers(230,302)) if rng.random()<.38 else 384
            azimuth=float(rng.uniform(-np.pi,np.pi))
            actor=ACTORS[split][int(rng.integers(len(ACTORS[split])))]
            bridge=None
            if tag=='fusion' and split=='train' and len(cells)==3 and rng.random()<.16:
                bridge=str(rng.choice(['hop','jumping_jack','lateral_jump','forward_jump','half_kneel','kneel','sit_back']))
                cells=cells[:2]
            split_jobs.append(dict(split=split,i=i,index=k,seed=SEED,tag=tag,cells=cells,bpm=bpm,
                                    body=actor,theta=azimuth,bottom=bottom,bridge=bridge))
        assert not extras and {c for row in split_jobs for c in row['cells']}==set(ids)
        jobs[split]=split_jobs
    for a in parts:
        for b in parts:
            if a!=b:assert not parts[a]&parts[b] and not set(ACTORS[a])&set(ACTORS[b])
        rows=jobs[a]
        print(a,len(rows),len(parts[a]),17*len(parts[a]),Counter(r['tag'] for r in rows),
              Counter(r['bridge'] for r in rows),flush=True)
    schedule=dict(version=1,seed=SEED,vocab=matrix['vocab'],actors=ACTORS,parts={k:sorted(v) for k,v in parts.items()},
                  coverage_seed=bank['seed'],jobs=jobs)
    key=digest(schedule)
    if (OUT/'plan.json').exists():
        assert digest(read(OUT/'plan.json'))==key,'Schedule changed. Give the run a new name.'
    else:atomic(OUT/'plan.json',schedule)
    return schedule

def jobs(plan):
    # Interleave validation/test and training to detect failures at the start.
    for j in range(256):
        block=plan['jobs']['train'][16*j:16*(j+1)]
        yield from block[:8]
        yield plan['jobs']['dev'][j]
        yield from block[8:]
        yield plan['jobs']['test'][j]

def location(job,kind):
    root=OUT if kind=='score' else CACHE
    suffix='.json' if kind=='score' else '.npz'
    return root/kind/job['split']/(str(job['i']).zfill(5)+suffix)

def feature_sizes(split):
    """Snapshot committed records with a single directory walk, including on SMB."""
    if split not in SIZES:raise KeyError(split)
    directory=CACHE/'features'/split
    try:
        files=os.scandir(directory)
    except FileNotFoundError:
        return {}
    with files:
        return {int(f.name[:5]):f.stat().st_size for f in files
                if re.fullmatch(r'[0-9]{5}\.npz',f.name) and f.is_file(follow_symlinks=False)}

if __name__=='__main__':make()
