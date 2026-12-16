"""Angle-only inclusion. Cover every natural back-facing sample on the held-out 7.5 Hz grid."""
from render_set import cam,truth,forward_bend,sys,np,H,O,P,D,W,json,time,os
from collections import Counter
L=H/'rear';B=P/'rear'
for d in [L,B,B/'rgb']:d.mkdir(exist_ok=True)
def main():
    rng=np.random.default_rng(7062)
    split={r['id']:r for r in json.loads((O/'lexicon/split.json').read_text())}
    cfg=json.loads((O/'portrait_gpu/jobs.json').read_text())
    sources=json.loads((O/'sixh/sources.json').read_text())
    jobs=[];labels=[];masks=[];short=[];coverage=Counter()
    for src in sources:
        k=src['id'];role=src['role']
        if k not in split:continue
        assert split[k]['role']==role
        a=np.fromfile(D/f'{k}.raw','f').reshape(-1,87)
        j=np.fromfile(D/f'{k}.bin','f').reshape(-1,17,3)
        if len(j)<100:short.append(k);continue
        lean=forward_bend(j);r=truth(src,a)
        yaw=np.arctan2(r[:,0,2],r[:,2,2])
        rear=abs(yaw)>=np.deg2rad(135)
        opts={'train':cfg[48:],'dev':cfg[:24],'test':cfg[24:48]}[role]
        def add(start,theta,kind,valid):
            sample=np.arange(start,start+100,4);C=cam(theta)
            rot=C@r[sample]
            back=abs(np.arctan2(rot[:,0,2],rot[:,2,2]))>=np.deg2rad(135)
            assert (back&valid).any()
            rig=j[start:start+100]
            offset=rig[:,11:13].mean((0,1));offset[1]=0
            u=(rig-offset)@C.T
            x=(u[:,:,0].min()+u[:,:,0].max())*.5
            d=max(rng.uniform(3.35,4.75),1.6-u[:,:,2].min());z=u[:,:,2]+d
            h=rng.uniform(.84,1.02)
            span=max(2.12,2.22*d*((abs(u[:,:,0]-x)+.18)/z).max()*16/9,2.22*d*((abs(u[:,:,1]-h)+.18)/z).max())
            c=opts[rng.integers(len(opts))].copy()
            assert int(c['wear'])!=10
            c.update(id=k,role=role,kind=kind,start=int(start),theta=float(theta),delta=offset.tolist(),offset=float(x),height=h,aim=h,distance=float(d),span=float(span),cut=None,
                     fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),bgseed=c['seed'],seed=44100000+len(jobs))
            p=(a[sample,10:13]-a[start,10:13])@C.T*.105
            labels.append(np.c_[p,rot.reshape(-1,9),lean[sample]])
            jobs.append(c);masks.append(valid)
        # Pad the last 100-frame render block by repeating the final pose in a local motion copy only if needed.
        n=len(a)
        if role!='train' and n%100:
            pad=100-n%100
            a=np.pad(a,((0,pad),(0,0)),mode='edge')
            j=np.pad(j,((0,pad),(0,0),(0,0)),mode='edge')
            r=np.pad(r,((0,pad),(0,0),(0,0)),mode='edge')
            lean=np.pad(lean,(0,pad),mode='edge')
            (B/'tails').mkdir(exist_ok=True)
            a[-100:].tofile(B/f'tails/{k}.raw')
        starts=np.arange(0,len(a)-99,100)
        natural=[u for u in starts if rear[u:u+100:4].any()]
        if role=='train':
            rng.shuffle(natural);natural=natural[:2]
        for st in natural:
            mask=st+np.arange(0,100,4)<n
            add(st,0.,'natural',mask)
            if st+100>n:jobs[-1]['tail']=True
        if role!='train':
            assert sum(int(rear[u:u+100:4].sum()) for u in natural)==int(rear[::4].sum())
            coverage[role]+=int(rear[::4].sum())
            # Recover even a one-frame excursion falling between ordinary sample times.
            runs=np.flatnonzero(np.diff(np.r_[False,rear,False])).reshape(-1,2)
            for left,right in runs:
                if ((left+3)//4)*4<right:continue
                mid=(left+right-1)//2
                st=mid-4*min(12,mid//4)
                while st+100>len(a) and mid-st<96 and st>=4:st-=4
                if st+100>len(a):
                    # Near an exact 100-frame boundary the last 1-3 frames need separate padding.
                    st=mid-96
                    suffix=n%100
                    if len(a)<st+100:
                        gap=st+100-len(a)
                        a=np.pad(a,((0,gap),(0,0)),mode='edge')
                        j=np.pad(j,((0,gap),(0,0),(0,0)),mode='edge')
                        r=np.pad(r,((0,gap),(0,0),(0,0)),mode='edge')
                        lean=np.pad(lean,(0,gap),mode='edge')
                mask=st+np.arange(0,100,4)==mid
                add(st,0.,'brief',mask)
                if st+100>n:
                    (B/'tails').mkdir(exist_ok=True)
                    a[st:st+100].tofile(B/f'tails/{k}_{st}.raw')
                    jobs[-1]['tail']=True
                coverage[role+'_brief']+=1
        # Fixed camera, varied actions and angular offsets, including the boundary of the rear sector.
        for b in range(5 if role=='train' else 4):
            st=int(rng.integers(0,n-99));anchor=st+4*int(rng.integers(25))
            deg=rng.uniform(135.1,146) if b==0 else rng.uniform(135.1,180)
            th=rng.choice([-1,1])*np.deg2rad(deg)-yaw[anchor]
            add(st,th,'rotated',np.ones(25,bool))
    groups={role:{split[r['id']]['hash'] for r in jobs if r['role']==role} for role in ('train','dev','test')}
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))
    order=rng.permutation(len(jobs))
    jobs=[jobs[i] for i in order]
    print('views',len(jobs),Counter((c['role'],c['kind']) for c in jobs),'short',short,'natural samples',coverage,flush=True)
    np.save(B/'labels.npy',np.asarray(labels,'f')[order]);np.save(B/'valid.npy',np.stack(masks)[order])
    (L/'plan.json').write_text(json.dumps(jobs))
    (L/'coverage.json').write_text(json.dumps(dict(samples=coverage,short=short)))
if __name__=='__main__':main()
