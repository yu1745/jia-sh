import csv,hashlib,json
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

def screen(j,y,m,r,idx,names,recipes,H,Q,prefix=''):
    # j contains 90 frames of context on each side and joints [5,6,11,12,15,16]
    N=len(m)
    assert j.shape==(N,420,6,3) and y.shape==(N,240,40)
    assert np.array_equal(m,[c['id'] for c in recipes])
    assert np.isfinite(j).all() and np.isfinite(y).all()
    sl=np.s_[:,90:330]
    sh,hip,ft=np.split(j,3,axis=2)
    a,b,p=[s.mean(2) for s in [sh,hip,ft]]
    norm=lambda x:np.linalg.norm(x,axis=-1)
    avg=lambda x,sd:gaussian_filter1d(x,sd,axis=1,mode='nearest')
    def band(x,sd=13.2):
        u=avg(x,1.05)
        return (u-avg(u,sd))[sl]
    def inflate(mask,radius):
        return maximum_filter1d(mask,2*radius+1,axis=1,mode='nearest')
    theta=np.array([c['theta'] for c in recipes])
    yaw=theta[:,None]+np.arctan2(y[:,:,32],y[:,:,33])
    co,si=np.cos(yaw),np.sin(yaw)
    def horizontal(x,k):
        if k==2:return co*x[:,:,0]-si*x[:,:,2]
        return si*x[:,:,0]+co*x[:,:,2]
    weights=np.ones((N,240,32),'f')
    summary={};events=[]
    def apply(tag,mask,channels,w):
        assert mask.shape==(N,240)
        summary[tag]=dict(frames=int(mask.sum()),windows=int(mask.any(1).sum()),weight=w,
            channels=[str(names[k]) for k in channels],positive={str(names[k]):int((abs(y[:,:,k][mask])>=.35).sum()) for k in channels})
        for k in channels:
            s=weights[:,:,k]
            s[mask]=np.minimum(s[mask],w)
        for n in np.flatnonzero(mask.any(1)):
            times=np.flatnonzero(np.diff(np.r_[False,mask[n],False].astype(int)))
            for start,end in times.reshape(-1,2):
                events.append([n,r[n],m[n],idx[n],start,end,tag,w,'|'.join(names[channels])])
    # Vertical shoulder lines make the ground-plane azimuth ill-conditioned. A collapsed
    # shoulder span in 3D is also unreliable, independent of actual viewing direction.
    shoulder=(sh[:,:,0]-sh[:,:,1])[sl]
    span=norm(shoulder)
    unstable=(span<.70*np.median(span,axis=1)[:,None])|(norm(shoulder[:,:,[0,2]])<.50*span)
    affected=inflate(unstable,8)
    apply('shoulder_axis',affected,[7,21],.15)
    apply('shared_heading',affected,[10,13],.55)
    # Single-frame spikes only. Do not penalize quick turns, consecutive fast steps or kicks.
    def spike(x):
        v=np.diff(x,axis=1)
        return np.pad((norm(v[:,:-1])>.05)&(norm(v[:,1:])>.05)&(norm(v[:,:-1]+v[:,1:])<.025),((0,0),(1,1)))[sl]
    apply('torso_reversal',inflate(spike(a)|spike(b),4),[0,1,2,4,5,6,7,13,14,15,16,17,21,22,31],.5)
    apply('foot_reversal',inflate(spike(p),4),[2,14,16,17,27,30],.5)
    # Flag a candidate only if the ankle midpoint excursion is >6.5 cm, opposite to
    # the activation, and neither upper body nor pelvis moves much along that axis.
    # World motion is filtered BEFORE projection onto each instantaneous heading.
    # This is a soft semantic uncertainty flag, not proof of a mislabeled action.
    foot={}
    for k in (2,14):
        bb,pp,aa=[horizontal(band(z),k) for z in [b,p,a]]
        t=y[:,:,k];positive=abs(t)>=.35
        suspect=(abs(pp)>.065)&(pp*t<0)&(abs(bb)<.025)
        quiet=suspect&(abs(aa)<.025)
        leg=ft[sl][:,:,:,1].max(2)>.19
        foot[str(names[k])]=dict(strong=int(positive.sum()),foot_dominant=int((positive&suspect).sum()),
                                  also_chest_quiet=int((positive&quiet).sum()),raised=int((positive&quiet&leg).sum()))
        apply('foot_dominant_'+str(names[k]),quiet&(abs(t)>=.25),[k],.50)
        apply('swing_leg_'+str(names[k]),quiet&(abs(t)>=.25)&leg,[k],.25)
    def stat(k):
        t=abs(y[:,:,k]);q=t>=.35;count=q.sum(1)
        return dict(positive=int(q.sum()),strong=int((t>=.60).sum()),windows=int((count>0).sum()),
                    motions=len(set(m[count>0])),windows_over_10=int((count>10).sum()),
                    top50_share=float(np.sort(count)[-50:].sum()/max(q.sum(),1)),
                    weighted_positive=float(weights[:,:,k][q].sum()),weight_loss=float((1-weights[:,:,k]).sum()))
    report=dict(n=N,ids=len(set(m)),id_starts=len(set((m[k],recipes[k]['start']) for k,i in enumerate(r))),
                unique_features=len(set(idx)),channels={str(names[k]):stat(k) for k in range(32)},
                rules=summary,foot=foot,affected_windows=int((weights<1).any((1,2)).sum()),
                affected_cells=int((weights<1).sum()),fractional_loss=float((1-weights).mean()),
                digest=hashlib.sha256(weights.tobytes()).hexdigest())
    assert np.isfinite(weights).all() and weights.min()>=0 and weights.max()<=1
    np.save(Q/(prefix+'weights.tmp.npy'),weights)
    (Q/(prefix+'weights.tmp.npy')).replace(Q/(prefix+'weights.npy'))
    np.savez(Q/(prefix+'order.npz'),source_rows=r,idx=idx,names=names,ids=m)
    with (H/(prefix+'intervals.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['train_index','source_row','motion','feature','first','stop_exclusive','reason','weight','channels'])
        writer.writerows(sorted(events))
    (H/(prefix+'report.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
    print(foot)
    print(summary)
    print('effective reduction',report['fractional_loss'],report['affected_windows'],report['affected_cells'])

    return weights,report
