"""Audit only V4 training rows. No edits to labels, old models or input files."""
import csv, hashlib, json
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
P=W/'semantic_v4'
Q=W/'v4_data_audit'
Q.mkdir(exist_ok=True)
L=np.load(P/'labels.npz')
N=int(L['train_end'])
r=L['source_rows'][:N];m=L['ids'][:N];idx=L['idx'][:N]
y=L['labels'][:N]
names=L['names']
assert N==1196 and y.shape==(N,240,40)
assert not set(m)&set(L['ids'][N:])
jobsfile=W/'semantic_proto/jobs.json'
assert hashlib.sha256(jobsfile.read_bytes()).hexdigest()==(P/'rig/manifest.sha256').read_text()
jobs=json.loads(jobsfile.read_text())
meta=list(csv.DictReader((H.parent/'semantic_v4/manifest.csv').open(encoding='utf-8-sig')))
assert np.array_equal(r,[k for k,a in enumerate(meta) if a['split']=='train'])
assert len(np.unique(idx))==N and np.isfinite(y).all()
assert np.array_equal(np.load(P/'all.npz')['labels'][r],y)
assert np.array_equal(np.load(W/'semantic_v3/labels.npz')['idx'][r],idx)
def load(i,k):
    c=jobs[i];a=meta[i]
    assert int(a['row'])==i and int(a['motion'])==c['id']==m[k]
    assert int(a['start'])==c['start'] and int(a['vj'])==idx[k]
    assert (W/f'jepa/probe/vj{idx[k]}.npy').is_file()
    with np.load(P/f'rig/{i}.npz') as data:
        assert data['avatar']==a['avatar']==c.get('actual',c['wear'])
        off=int(data['offset']);j=data['j']
    # Preserve real pre/post roll for the .44 s Gaussian, including near boundaries.
    assert off==min(90,c['start']) and off+240<=len(j) and np.isfinite(j).all()
    return np.pad(j[:,[5,6,11,12,15,16]],((90-off,330+off-len(j)),(0,0),(0,0)),mode='edge')
j=np.stack([load(i,k) for k,i in enumerate(r)])
from rules import screen
screen(j,y,m,r,idx,names,[jobs[i] for i in r],H,Q)
