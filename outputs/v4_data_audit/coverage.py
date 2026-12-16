"""Read-only pairing and pose coverage checks. Selection uses training rows only."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
L=np.load(W/'semantic_v4/labels.npz')
N=int(L['train_end'])
r=L['source_rows'];m=L['ids']
jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
y=L['labels'][:N]
gt=np.load(W/'jepa/followup/targets.npy',mmap_mode='r')
digests=[]
err=0.
for n,i in enumerate(r):
    c=jobs[i];f=c['start']
    path=W/f"sixh/motion/{c['id']}"
    q=np.memmap(path.with_suffix('.bin'),'f','r').reshape(-1,17,3)[f:f+240,5:]
    digests.append(hashlib.sha256(np.round(np.diff(q,axis=0),3).tobytes()).hexdigest())
    if n<N:
        assert L['idx'][n]==i+237
        raw=np.memmap(path.with_suffix('.raw'),'f','r').reshape(-1,87)
        pos=raw[f:f+240,10:13].astype(float)*.105
        a=c['theta'];co,si=np.cos(a),np.sin(a)
        C=np.array([[co,0,si],[0,1,0],[-si,0,co]])
        err=max(err,float(np.max(abs((pos-pos[0])@C.T-gt[i,:,:3]))))
assert err<.00003
out=dict(unique_train_fingerprints=len(set(digests[:N])),
         overlap=len(set(digests[:N])&set(digests[N:])),max_root_error=err,views={},balanced={})
yaw=abs(np.degrees(np.arctan2(y[:,:,32],y[:,:,33])))
channels=[13,7,2,14,15,21]
for label,sel in [('front',yaw<45),('back',yaw>135),('side',(yaw>=45)&(yaw<=135))]:
    d=dict(frames=int(sel.sum()))
    for k in channels:
        p=(abs(y[:,:,k])>=.35)&sel
        d[str(L['names'][k])]=dict(frames=int(p.sum()),windows=int(p.any(1).sum()),ids=len(set(m[:N][p.any(1)])))
    out['views'][label]=d
for k in channels:
    t=y[:,:,k];q=np.minimum((t>=.35).sum(1),(t<=-.35).sum(1))
    out['balanced'][str(L['names'][k])]={str(j):dict(windows=int((q>=j).sum()),ids=len(set(m[:N][q>=j]))) for j in [1,5,10,20]}
(H/'coverage.json').write_text(json.dumps(out,indent=2))
weights=np.load(W/'v4_data_audit/weights.npy')
order=np.load(W/'v4_data_audit/order.npz')
assert np.array_equal(r[:N],order['source_rows']) and np.array_equal(L['idx'][:N],order['idx'])
assert weights.shape==(N,240,32) and weights.dtype==np.float32
assert hashlib.sha256(weights.tobytes()).hexdigest()==json.loads((H/'report.json').read_text())['digest']
# Rank only; do not generate or modify existing training data.
with (H/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['channel','train_index','source_row','motion','start','feature','positive','negative','front_active','back_active','theta_rad','first_for_motion'])
    for k in channels:
        t=y[:,:,k];valid=weights[:,:,k]==1
        pos=((t>=.35)&valid).sum(1);neg=((t<=-.35)&valid).sum(1)
        front=((abs(t)>=.35)&valid&(yaw<45)).sum(1)
        back=((abs(t)>=.35)&valid&(yaw>135)).sum(1)
        seen=set()
        for n in np.argsort(-np.minimum(pos,neg),kind='stable'):
            if min(pos[n],neg[n])<5:break
            c=jobs[r[n]]
            writer.writerow([L['names'][k],n,r[n],m[n],c['start'],L['idx'][n],pos[n],neg[n],front[n],back[n],c['theta'],int(m[n] not in seen)])
            seen.add(m[n])
print(out['unique_train_fingerprints'],out['overlap'],err)
print(out['views']['back'])

