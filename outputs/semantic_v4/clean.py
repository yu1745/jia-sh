"""Filter complete training windows, keep the old IDs and every evaluation window."""
from rigs import *
import csv
from collections import Counter
from scipy.ndimage import maximum_filter1d,minimum_filter1d,gaussian_filter1d
from isolation import score,cfg,names,K,mix,s
def longest(v):
    edge=np.flatnonzero(np.diff(np.r_[False,v,False].astype(int)))
    return int(np.max(edge[1::2]-edge[::2],initial=0))
def support_distance(j):
 hip=j[:,11:13].mean(1);feet=j[:,15:17]
 # Proxy for support, not a simulator. 3D horizontal distance to ankle segment.
 mass=.50*hip+.30*j[:,5:7].mean(1)+.10*j[:,0]+.10*j[:,13:15].mean(1)
 d=(feet[:,1]-feet[:,0])[:,[0,2]]
 vec=(mass-feet[:,0])[:,[0,2]]
 proj=(vec*d).sum(1)/(d*d).sum(1).clip(.0001)
 dist=np.linalg.norm(vec-d*proj.clip(0,1)[:,None],axis=1)
 return dist

def checks(j,c):
    # All lengths below refer to the current Rocketbox world scale. Feet are ankle joints.
    f=j[:,15:,1].min(1);k=j[:,13:15,1]
    h=j[:,11:13,1].mean(1)
    co,si=np.cos(c['theta']),np.sin(c['theta'])
    d=c['distance']-j[:,:,0]*si-j[:,:,2]*co
    scale=192/np.tan(np.radians(c['fov'])/2)
    u=112+(j[:,:,0]*co-j[:,:,2]*si-c['offset'])*scale/d
    v=192-(j[:,:,1]-c['height'])*scale/d
    projected=float(np.median(scale/d[:,11:13])*1.70/384)
    move=np.linalg.norm(np.diff(j,axis=0),axis=-1)
    off=longest((f>.235))
    unsupported=longest(f>.15)
    seated=longest((h<.40)&(h<k.min(1)+.015))
    ground=longest((k.min(1)<.015)|(f<.005)|(h<.12))
    idle=longest(move.max(1)<.001)
    flags=[]
    if ground>=3:flags.append('ground')
    if seated>=18:flags.append('seated')
    if off>=21:flags.append('airborne')
    if unsupported>=45:flags.append('unsupported')
    if projected<.40:flags.append('too_small')
    if ((u<4)|(u>220)|(v<0)|(v>384)|(d<=0)).any():flags.append('outside')
    if move[:,13:15].max()>.42 or move.max()>.58:flags.append('jump_cut')
    if idle>=90 or (move.max(1)<.005).mean()>.78:flags.append('idle')
    # Reject repeated large excursions. Borderline clips need visual review
    # because momentum can carry a dancer beyond the support base.
    gap=support_distance(j)
    if not np.isfinite(gap).all() or (gap>.35).sum()>=10:flags.append('support_gap')
    return dict(flags=flags,support_peak=float(gap.max()),review_support=bool(gap.max()>.30),ground=ground,seated=seated,airborne=off,unsupported=unsupported,projected=round(projected,4),
                max_knee_step=round(float(move[:,13:15].max()),4),idle=idle)
def row(i):
    c=jobs[i]
    with np.load(P/f'rig/{i}.npz') as data:
        assert data['avatar']==avatar(c)
        j=data['j'].astype(float);offset=int(data['offset'])
    sl=slice(offset,offset+240)
    check=checks(j[sl],c)
    x,h,a=score(j,theta=c['theta'],visible=sl)
    y=np.column_stack([x,np.sin(np.radians(h)),np.cos(np.radians(h)),a])[sl]
    assert np.isfinite(y).all() and len(y)==240
    angles=np.stack([np.degrees(s.heading(j[:,k]-j[:,k+1])) for k in (11,5)],1)
    return y,angles[sl]-np.degrees(c['theta']),check
def audit(y,ang):
    h=y[:,:,13];ch=y[:,:,7]
    strong=abs(h)>=.35
    out={}
    for i,channel in enumerate([h,ch]):
        a=gaussian_filter1d(ang[:,:,i],1.2,axis=1)
        span=maximum_filter1d(a,15,axis=1,mode='nearest')-minimum_filter1d(a,15,axis=1,mode='nearest')
        m=abs(channel)>=.35
        out[['hip','chest'][i]]=dict(strong=int(m.sum()),same_sign=int((m&(h*ch>0)).sum()),
             strong_both=int((m&strong&(abs(ch)>=.35)).sum()),isolated=int((m&(abs([ch,h][i])<.1)).sum()),
             opposite_sign=int((m&(h*ch<0)).sum()),slow=int((m&(span<3)).sum()),
             stationary=int(m[np.ptp(a,axis=1)<3].sum()),low=int((m&(y[:,:,3]>=.35)).sum()))
    return out
def run():
    assert (P/'rig/manifest.sha256').read_text()==hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert np.array_equal(names,orig['names'])
    old=orig['labels']
    ids,idx=orig['ids'],orig['idx']
    assert not set(ids[:N])&set(ids[N:]) and not set(ids[N:D])&set(ids[D:])
    labels=np.empty_like(old);angles=np.zeros((len(ids),240,2),'f')
    rows=[];reasons=Counter()
    for i,c in enumerate(jobs):
        labels[i],angles[i],qc=row(i)
        train=i<N
        status=('quarantine' if qc['flags'] else 'train') if train else ('dev' if i<D else 'test')
        if train:reasons.update(qc['flags'])
        rows.append(dict(row=i,motion=c['id'],start=c['start'],avatar=avatar(c),vj=int(idx[i]),split=status,
                         **dict(qc,flags='|'.join(qc['flags']))))
    keep=np.array([r['row'] for r in rows if r['split']=='train'])
    combined=np.r_[keep,N:len(ids)]
    with (H/'manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    np.savez(P/'all.npz',labels=labels,angles=angles,keep=keep,idx=idx,names=names,ids=ids)
    np.savez(P/'labels.npz',labels=labels[combined],idx=idx[combined],names=names,ids=ids[combined],
        source_rows=combined,train_end=len(keep),dev_end=len(keep)+D-N)
    def pair(mask):return dict(before=audit(old[mask],angles[mask]),after=audit(labels[mask],angles[mask]))
    focus={}
    for i in [1385,1146,739,942,352,1051,163,627,1362,1575]:
        focus[i]=dict(qc=rows[i],counts=pair([i]))
    stats=dict(train_before=N,train_after=len(keep),motions_before=len(set(ids[:N])),motions_after=len(set(ids[keep])),
        reasons=reasons,unchanged_eval=len(ids)-N,all=pair(slice(0,N)),retained=pair(keep),prior_examples=focus)
    (H/'audit.json').write_text(json.dumps(stats,indent=2))
    (H/'seeds_v4.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    print({k:v for k,v in stats.items() if k!='prior_examples'})
    print([(i,d['qc']['flags']) for i,d in focus.items()])
    assert stats['all']['after']['hip']['stationary']==stats['all']['after']['chest']['stationary']==0
    assert focus[1146]['counts']['after']['hip']['strong']==0
if __name__=='__main__':run()
