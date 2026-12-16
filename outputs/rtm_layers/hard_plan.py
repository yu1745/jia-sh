"""Sample difficult motions using the VMD rig. New evaluation windows avoid earlier evaluation footage."""
from render_set import cam,truth,forward_bend,sys,np,H,O,P,D,W,json,time,os
from collections import defaultdict,Counter
L=H/'hard';B=P/'hard'
for d in [L,B,B/'rgb']:d.mkdir(exist_ok=True)
def poses(j):
    lean=forward_bend(j)
    hip=j[:,11:13,1].mean(1)
    a=j[:,11:13]-j[:,13:15];b=j[:,13:15]-j[:,15:17]
    bent=((a*b).sum(-1)<.45*np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)).all(1)
    squat=(hip<.69)&bent
    return lean,squat
def main():
    rng=np.random.default_rng(12824)
    split={r['id']:r for r in json.loads((O/'lexicon/split.json').read_text())}
    cfg=json.loads((O/'portrait_gpu/jobs.json').read_text())
    seen=defaultdict(list)
    for r in json.loads((H/'jobs.json').read_text())+json.loads((H/'large/plan.json').read_text()):seen[r['id']].append(r['start'])
    sources=json.loads((O/'sixh/sources.json').read_text())
    rng.shuffle(sources)
    pool=defaultdict(list)
    for src in sources:
        k=src['id'];role=src['role']
        if k not in split:continue
        assert split[k]['role']==role
        a=np.fromfile(D/f'{k}.raw','f').reshape(-1,87)
        j=np.fromfile(D/f'{k}.bin','f').reshape(-1,17,3)
        if len(j)<100:continue
        lean,squat=poses(j);bend=(lean>=30)&(lean<=110)
        r=truth(src,a)
        starts=np.arange(0,len(j)-99,5)
        def density(v,n=100):
            z=np.r_[0,np.cumsum(v)]
            return z[starts+n]-z[starts]
        clean=(density(np.linalg.norm(np.diff(a[:,10:13],axis=0),axis=-1)>1.4,99)==0)
        clean&=density((abs(a[:,11])>7.5)|(j[:,11:13,1].mean(1)<.12))==0
        for old in seen[k]:clean&=abs(starts-old)>=(15 if role=='train' else 100)
        bendcount=density(bend);squatcount=density(squat)
        score={'combo':density(bend&squat),'bend':bendcount+.5*density(bend&(lean>=50)),'squat':squatcount,'side':density((abs(lean)<26)&~squat)}
        for kind,limit,minimum in [('combo',2,14),('bend',4,18),('squat',4,18),('side',2,65)]:
            candidates=clean&(score[kind]>=minimum)
            if kind=='bend':candidates&=bendcount>=16
            take=np.flatnonzero(candidates)
            if not len(take):continue
            val=score[kind][take]+rng.uniform(0,12,len(take))
            count=0
            for loc in take[np.argsort(-val)]:
                if not clean[loc]:continue
                start=int(starts[loc]);sl=slice(start,start+100);sample=np.arange(start,start+100,4)
                if np.ptp(j[sl,5:7],axis=0).max()<.045:continue
                active=dict(combo=squat&bend,bend=bend,squat=squat,side=np.ones(len(j),bool))[kind][sample]
                if active.sum()<(12 if kind=='side' else 4):continue
                mid=sample[np.flatnonzero(active)[len(np.flatnonzero(active))//2]]
                yaw=np.arctan2(r[mid,0,2],r[mid,2,2])
                views=[]
                sign=rng.choice([-1,1])
                for name,ang in [('side',sign*rng.uniform(76,104)),('oblique',-sign*rng.uniform(20,66)),('reverse',-sign*rng.uniform(74,108) if rng.random()<.58 else sign*rng.uniform(132,182))]:
                    th=float(np.deg2rad(ang)-yaw);C=cam(th)
                    offset=j[sl,11:13].mean((0,1));offset[1]=0
                    u=(j[sl]-offset)@C.T
                    x=(u[:,:,0].min()+u[:,:,0].max())*.5
                    d=rng.uniform(3.35,4.75);z=u[:,:,2]+d
                    if z.min()<1:continue
                    h=rng.uniform(.84,1.02)
                    span=max(2.12,2.22*d*((abs(u[:,:,0]-x)+.18)/z).max()*16/9,2.22*d*((abs(u[:,:,1]-h)+.18)/z).max())
                    if span>5.3:continue
                    rot=C@r[sample]
                    side=(np.abs(np.rad2deg(np.arctan2(rot[:,0,2],rot[:,2,2])))-90)
                    if name=='side' and (active&(abs(side)<=30)).sum()<3:continue
                    opts={'train':cfg[48:],'dev':cfg[:24],'test':cfg[24:48]}[role]
                    c=opts[rng.integers(len(opts))].copy()
                    assert int(c['wear'])!=10
                    c.update(id=k,role=role,kind=kind,view=name,start=start,theta=th,delta=offset.tolist(),offset=float(x),height=h,aim=h,distance=d,span=float(span),cut=None,
                             fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),bgseed=c['seed'])
                    p=(a[sample,10:13]-a[start,10:13])@C.T*.105
                    views.append((c,np.c_[p,rot.reshape(-1,9),lean[sample],squat[sample]]))
                if len(views)<2 or views[0][0]['view']!='side':continue
                pool[role,kind].append((count,views))
                count+=1;clean&=abs(starts-start)>=100
                if count==limit:break
    jobs=[];labels=[]
    for role in ['train','dev','test']:
        for kind,budget in [('combo',450),('bend',1050),('squat',950),('side',650)]:
            options=pool[role,kind];rng.shuffle(options);options.sort(key=lambda t:t[0])
            sample=options[:budget if role=='train' else max(36,budget//13)]
            print(role,kind,len(sample),len(options),flush=True)
            for _,views in sample:
                for c,t in views:
                    c['seed']=32100000+len(jobs);jobs.append(c);labels.append(t)
    rng_order=rng.permutation(len(jobs))
    jobs=[jobs[i] for i in rng_order]
    groups={role:{split[r['id']]['hash'] for r in jobs if r['role']==role} for role in ('train','dev','test')}
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))
    print('views',len(jobs),Counter(c['role'] for c in jobs))
    np.save(B/'labels.npy',np.asarray(labels,'f')[rng_order])
    (L/'plan.json').write_text(json.dumps(jobs))
if __name__=='__main__':main()
