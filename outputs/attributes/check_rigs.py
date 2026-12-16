"""Paired kinematic check. Scores include the same IK targets re-solved per avatar."""
import csv
from extract import *
from concurrent.futures import ThreadPoolExecutor

def audit():
    # 12 clips from the original validation partition. Same 4 seconds per motion, same time IDs.
    ids=np.load(W/'lexicon/dev_ids.npy')
    batch=[]
    for k in np.unique(ids[:,0])[:12]:
        starts=ids[ids[:,0]==k,1]
        f=starts[len(starts)//2]
        batch.append(np.fromfile(W/f'sixh/motion/{k}.raw','<f4',count=120*87,offset=int(f)*348).reshape(120,87))
    raw=np.concatenate(batch)
    def get(key):
        j=canonical(pose(raw,key))
        assert np.isfinite(j).all()
        def size(i): return np.linalg.norm(j[:,i]-j[:,i+2],axis=1).mean()*1000
        row=dict(avatar=key,upper_arm_mm=round(size(0),2),forearm_mm=round(size(2),2),
                 thigh_mm=round(size(6),2),shin_mm=round(size(8),2))
        assert min(list(row.values())[1:])>100
        return row,extract(j,30)

    _,ref=get('01')
    keys=sorted(p.stem for p in (W/'rocket').glob('*.glb') if p.stem not in {'06','10','16'})
    keys+=sorted(p.stem for p in (W/'rocket/procedural').glob('p*.glb'))
    rows=[]
    with ThreadPoolExecutor(4) as pool:
        for row,d in pool.map(get,keys):
            def col(k): return list(d['names']).index(k)
            for k in ('bend','lean_left','left_elbow','left_knee','right_knee','leg_spread'):
                i=col(k)
                ok=d['valid'][:,i]&ref['valid'][:,i]
                err=d['state'][ok,i]-ref['state'][ok,i]
                row[k+'_mae_deg']=round(float(np.degrees(abs(err)).mean()),3)
            for k in ('hip','shoulder'):
                i=col(k+'_heading_sin')
                ok=d['valid'][:,i]&ref['valid'][:,i]
                y,x=[a['state'][ok,i:i+2] for a in [d,ref]]
                row[k+'_heading_mae_deg']=round(float(np.degrees(abs(np.arctan2(
                    x[:,0]*y[:,1]-x[:,1]*y[:,0],(x*y).sum(1)))).mean()),3)
            rows.append(row)
    with (HERE/'rig_check.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(keys),len(raw))
if __name__=='__main__': audit()
