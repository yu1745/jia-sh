"""Rebuild supervision with the same rig and root transform as the cached 224 x 384 renders."""
from pathlib import Path
import numpy as np,json,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
P=W/'semantic_v4'
P.mkdir(exist_ok=True)
manifest=W/'semantic_proto/jobs.json'
jobs=json.loads(manifest.read_text())
orig=np.load(W/'semantic_v3/labels.npz')
N=1764
D=1806
def avatar(c):
    return c['bank'][-2:] if c['bank'] in ('full02','full04') else c.get('actual',c['wear'])
rig=H.parent/'motion/rig.cjs'
def generate(k):
    rows=[i for i,c in enumerate(jobs) if avatar(c)==k]
    for start in range(0,len(rows),36):
        group=rows[start:start+36]
        clips=[]
        for i in group:
            c=jobs[i];f=c['start']
            raw=np.memmap(W/f"sixh/motion/{c['id']}.raw",'f','r').reshape(-1,87)
            # up to 3s real context each side. Track boundaries are not padded for scoring.
            lo=max(f-90,0);a=raw[lo:f+330].copy()
            for u in (10,53,80):a[:,u:u+3]-=np.array(c['delta'])/.105
            clips.append((a,f-lo))
        out=subprocess.run(['node',str(rig),'--stdio',k],input=np.concatenate([a for a,_ in clips]).tobytes(),stdout=subprocess.PIPE,check=True)
        j=np.frombuffer(out.stdout,'<f4').reshape(-1,17,3)
        assert np.isfinite(j).all()
        for i,(a,offset) in zip(group,clips):
            joints=j[:len(a)].copy();joints[:,:,2]*=-1
            np.savez(P/f'rig/{i}.npz',j=joints,offset=offset,avatar=k)
            j=j[len(a):]
        assert len(j)==0
    print(k,len(rows),flush=True)
if __name__=='__main__':
    assert np.array_equal(orig['ids'],[c['id'] for c in jobs])
    (P/'rig').mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(generate,sorted(set(map(avatar,jobs)))))
    (P/'rig/manifest.sha256').write_text(hashlib.sha256(manifest.read_bytes()).hexdigest())
