"""Audit provenance, disjoint IDs, input time axes, and held-out event boundaries."""
from pathlib import Path
import numpy as np,json,csv,hashlib,collections
H=Path(__file__).resolve().parent
R=H.parents[1]
W=R/'work'
P=W/'motion_bridge'
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def check():
    jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
    jobids=[{r['id'] for r in part} for part in (jobs[:1764],jobs[1764:1806],jobs[1806:])]
    assert [len(g) for g in jobids]==[791,42,65] and len(set.union(*jobids))==898
    report={}
    ids=[]
    for role in ('train','dev','test'):
        a=np.load(W/f'lexicon/{role}.npy',mmap_mode='r')
        b=np.load(W/f'lexicon/{role}_ids.npy')
        good=(np.diff(b[:,0])==0)&(np.diff(b[:,1])==120)&(np.linalg.norm(a[1:,0,51:54]-a[:-1,-1,51:54],axis=1)<=.15)
        valid=set(b[:-1][good,0])
        if role=='train':valid-=jobids[1]|jobids[2]
        ids.append(valid)
        report[role]=dict(ids=sorted(map(int,valid)),source_count=len(valid),file_sha256=sha(W/f'lexicon/{role}.npy'))
    assert len(set.union(*ids))==sum(map(len,ids))
    assert not(ids[0]&(jobids[1]|jobids[2])) and ids[2]==jobids[2]
    # Check exact duplicate clips among sampled chunks independent of source ID.
    fingerprints=[]
    for role,keep in zip(('train','dev','test'),ids):
        a=np.load(W/f'lexicon/{role}.npy',mmap_mode='r')
        b=np.load(W/f'lexicon/{role}_ids.npy')
        fingerprints.append({hashlib.sha256(seg[:,15:51].tobytes()).digest() for seg,k in zip(a,b[:,0]) if k in keep})
    report['exact_120f_matches']=[len(fingerprints[0]&f) for f in fingerprints[1:]]
    a=np.load(P/'emokine.npz')
    seq=a['seq']
    assert np.array_equal(seq,np.arange(1,10).repeat(7))
    report['paired']={'train':list(range(1,7)),'dev':[7],'test':[8,9],
        'cv_test':[[i for i in range(1,10) if (i-1)%3==k] for k in range(3)]}
    for key in ('paired_rgb','paired_rgb_pca'):
        packed=np.load(P/(key+'.npz'))
        assert np.array_equal(a['keys'],packed['keys'])
        assert packed['rgb'].shape==(63,60,1312) and np.isfinite(packed['rgb']).all()
    counts={};ranges=collections.defaultdict(list)
    for table in ('annotations.csv','extra.csv'):
        path=H.parent/'manual_audit'/table
        with path.open(encoding='utf-8-sig') as file:rows=list(csv.DictReader(file))
        counts[table]=dict(rows=len(rows),sha256=sha(path),status=dict(collections.Counter(r['status'] for r in rows)))
        assert len({r['id'] for r in rows})==len(rows)
        for r in rows:
            src=r['source']
            lo=int(r['start_f']);hi=int(r['end_f'])
            assert 0<=lo<hi<=dict(first=2700,second=2550,occlusion=8880,wide=3727)[src]
            if r['status']=='present':assert lo<=int(r['peak_f'])<hi
            if table=='extra.csv':
                assert all(hi<=t*30 or lo>=(t+8)*30 for t in (8,24,44,68))
            key=src,r['action']
            assert all(hi<=u or lo>=v for u,v in ranges[key])
            ranges[key].append((lo,hi))
    report['audit']=counts
    for name in ('first','second','occlusion','wide'):
        ref=np.load(H.parent/f'semantic_proto/real/{name}.npz')
        for prefix in ('','pca_'):
            p=np.load(P/f'{prefix}hold_{name}.npz')
            assert np.array_equal(ref['starts'],p['starts']) and len(p['rgb'])==len(p['starts'])
    print('motion ids',list(map(len,ids)),'identical clip overlaps',report['exact_120f_matches'],'event rows',sum(v['rows'] for v in counts.values()))
    (H/'splits.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':check()
