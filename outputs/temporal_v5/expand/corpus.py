"""Training-only source inventory. Track independent time separately from extra views."""
from pathlib import Path
import os,sys,json,hashlib,csv
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
O=PROJECT/'outputs'
RUN='c40_expand01'
LOG=PROJECT/'cache/runs'/RUN
SAVE=PROJECT/'artifacts/runs'/RUN
BASE=LOG.parent/'c40_pure_indoor01'
for p in (LOG,SAVE,LOG/'raw',LOG/'labels',LOG/'features'):p.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(HERE.parent/'native'),str(O/'factorial_v5')]
from dataset import recipes,N,D,L,n,W,lab,P,trainrows
old=[recipes[i] for i in trainrows]
original=defaultdict(set)
for c in old:original[c['id']].add(c['start'])
held={c['id'] for c in recipes[N:L]}
manifest=json.loads((PROJECT/'data/manifests/motions.json').read_text(encoding='utf8'))
allowed={c['id'] for c in manifest if c['role']=='train'}-held
assert set(original)<=allowed and sum(map(len,original.values()))==1342
assert all(np.all(np.diff(sorted(a))>=240) for a in original.values())
for c in manifest:
    if c['role']!='train':held.add(c['id'])
assert not held&allowed
TARGET=13420
ROSTER=('01','03','05','07','08','09','11','12','13','14','15','17','m01','m04','m08','m12')

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8',newline='\n')
    tmp.replace(path)
def rawfile(k):
    return W/f'sixh/motion/{k}.raw' if k<20000 else LOG/f'raw/{k}.raw'
@lru_cache(maxsize=32)
def raw(k):
    return np.memmap(rawfile(k),'<f4','r').reshape(-1,87)
def available(k):
    end=0
    for start in sorted(original.get(k,())):
        if start-end>=240:yield end,start
        end=start+240
    length=rawfile(k).stat().st_size//348
    if length-end>=240:yield end,length
def intervals(k):
    for lo,hi in available(k):
        count,spare=divmod(hi-lo,240)
        # Distribute slack over the range. No sliding windows in the primary sample.
        yield from [lo+j*240+int(spare*(j+.5)/count) for j in range(count)]

def previous_train():
    # Earlier training inventory only. No unassigned or held-out files.
    path=O/'training/mining/inventory/candidates.csv'
    with path.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    with (PROJECT/'data/manifests/vmd.csv').open(encoding='utf-8-sig') as f:files=list(csv.DictReader(f))
    byblob={p['git_blob'] for p in manifest}
    indexed={Path(p['path']).stem:p for p in files}
    seen={p['sha256'] for p in files if p['motion_id']}
    result=[]
    for r in sorted(rows,key=lambda x:x['git_blob']):
        key=r['git_blob']
        if r['split']!='train' or r['issue'] or key in byblob or key not in indexed:continue
        f=indexed[key]
        if f['sha256'] in seen:continue
        seen.add(f['sha256'])
        result.append(dict(id=20000+len(result),file=f['path'],sha256=f['sha256'],usage=r['usage'],source=key,role='train'))
    return result

def convert(record):
    k=record['id'];f=PROJECT/record['file'];dest=rawfile(k)
    assert record['role']=='train' and digest(f)==record['sha256']
    if dest.exists():return k
    sys.path.insert(0,str(O))
    import vmd6 as v
    side=['肩','腕','腕捩','ひじ','手捩','手首','足','足IK']
    v.NAMES=tuple(dict.fromkeys(v.NAMES+('首','頭')+tuple(s+name for s in '左右' for name in side)))
    tracks,end,_=v.read(f.read_bytes())
    if not 239<=end<=60000:return None
    def get(name):return v.sample(tracks.get(name),end+1)
    def q(name):return get(name)[1]
    pos,base=get(None)
    for name in v.ROOT:
        p,r=get(name)
        pos+=v.rotate(base,p)
        base=v.mul(base,r)
    cols=[np.zeros((end+1,10)),pos,v.mul(base,q(v.LOW)),v.mul(base,q(v.HIGH)),q(v.CHEST),q('首'),q('頭')]
    for s in '左右':
        cols.extend([q(s+'肩'),v.mul(q(s+'腕'),q(s+'腕捩')),v.mul(q(s+'ひじ'),q(s+'手捩')),q(s+'手首'),q(s+'足'),*v.world_foot_ik(get,s)])
    data=np.column_stack(cols).astype('<f4')
    assert data.shape==(end+1,87) and np.isfinite(data).all()
    tmp=dest.with_suffix('.partial');data.tofile(tmp);tmp.replace(dest)
    return k

def frames(c,context=0):
    k,start=c['id'],c['start']
    lo=max(0,start-context)
    a=raw(k)[lo:start+240+context].copy()
    for col in (10,53,80):a[:,col:col+3]-=np.array(c['delta'])/.105
    return a,slice(start-lo,start-lo+240)
