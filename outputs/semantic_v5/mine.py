"""Mine non-overlapping windows from training dances only. Confirm labels on the rendered rig."""
import sys,json,time,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'semantic_v4'))
from rigs import jobs,W,rig,subprocess
from clean import checks,score
from isolation import isolation
from scipy.ndimage import gaussian_filter1d,uniform_filter1d
P=W/'semantic_v5';P.mkdir(exist_ok=True)
from concurrent.futures import ThreadPoolExecutor
old=jobs[:1764]
def mine(k):
    z=np.memmap(W/f'sixh/motion/{k}.bin','f','r').reshape(-1,17,3)
    if len(z)<240:return []
    j=z*np.array([1.,1.,-1.])
    h,c,_=isolation(gaussian_filter1d(j,1.05,axis=0),30)
    starts=np.arange(0,len(z)-239,30)
    for o in old:
        if o['id']==k:starts=starts[abs(starts-o['start'])>=240]
    if not len(starts):return []
    def span(q):
        a=np.r_[0,np.cumsum(q)]
        return a[starts+240]-a[starts]
    def strength(x):
        a,b=span(x>12.6),span(x<-12.6)
        return np.minimum(a,b)*2+.22*(a+b)+.08*span(abs(x)>8)
    motion=np.r_[0,np.linalg.norm(np.diff(z,axis=0),axis=-1).max(1)]
    bad=span((motion>.44)|(z[:,11:13,1].mean(1)<.25)|(z[:,15:,1].min(1)>.24))
    a,b=strength(h),strength(c)
    quality=(a+.55*b)*np.exp(-.32*bad)
    rng=np.random.default_rng(41342+k)
    out=[]
    for ix in np.argsort(-quality):
        if quality[ix]<8 or len(out)>=2:break
        start=int(starts[ix])
        if any(abs(u['start']-start)<240 for u in out):continue
        x=z[start:start+240];delta=x[:,11:13].mean((0,1));delta[1]=0
        theta=rng.uniform(-.45,.45);co,si=np.cos(theta),np.sin(theta)
        r=(x-delta)@np.array([[co,0,-si],[0,1,0],[si,0,co]])
        d=rng.uniform(3.6,4.7);dep=r[:,:,2]+d
        offset=(r[:,:,0].min()+r[:,:,0].max())*.5;aim=rng.uniform(.90,1.02)
        if dep.min()<1:continue
        spanY=max(2.12,2.1*d*((abs(r[:,:,0]-offset)+.12)/dep).max()*16/9,2.1*d*((abs(r[:,:,1]-aim)+.16)/dep).max())
        if spanY>3.78:continue
        config=old[rng.integers(len(old))].copy()
        config.update(id=k,wear=config['actual'],start=start,height=aim,aim=aim,distance=d,offset=float(offset),delta=delta.tolist(),
            theta=theta,fov=float(np.rad2deg(2*np.arctan(spanY/(2*d)))),cut=None,rank=float(quality[ix]))
        out.append(config)
    return out
def rerig(group):
    clips=[]
    for c in group:
        f=c['start']
        raw=np.memmap(W/f"sixh/motion/{c['id']}.raw",'f','r').reshape(-1,87)
        lo=max(f-90,0);a=raw[lo:f+330].copy()
        for u in (10,53,80):a[:,u:u+3]-=np.array(c['delta'])/.105
        clips.append((a,f-lo))
    out=subprocess.run(['node',str(rig),'--stdio',group[0]['wear']],input=np.concatenate([a for a,_ in clips]).tobytes(),stdout=subprocess.PIPE,check=True)
    j=np.frombuffer(out.stdout,'<f4').reshape(-1,17,3)
    assert np.isfinite(j).all()
    results=[]
    for c,(a,offset) in zip(group,clips):
        joints=j[:len(a)].copy();joints[:,:,2]*=-1;j=j[len(a):]
        sl=slice(offset,offset+240)
        if checks(joints[sl],c)['flags']:continue
        x,h,axes=score(joints,theta=c['theta'],visible=sl)
        y=np.column_stack([x,np.sin(np.radians(h)),np.cos(np.radians(h)),axes])[sl]
        if not np.isfinite(y).all():continue
        m=(abs(y[:,[13,7]])>=.35).sum(0)
        if m.sum()<14:continue
        c['count']=m.tolist()
        results.append((c,y,joints[sl]))
    return results
if __name__=='__main__':
    t=time.time()
    keys=sorted(set(c['id'] for c in old))
    assert not set(keys)&{v['id'] for v in jobs[1764:]}
    with ThreadPoolExecutor(4) as ex:
        pool=sum(ex.map(mine,keys),[])
        print('candidates',len(pool),round(time.time()-t,1))
        groups=[]
        for w in sorted(set(c['wear'] for c in pool)):
            g=[c for c in pool if c['wear']==w]
            groups.extend([g[k:k+45] for k in range(0,len(g),45)])
        results=sum(ex.map(rerig,groups),[])
    used=set();extra=[]
    for c,y,j in sorted(results,key=lambda r:-(r[0]['count'][0]+.45*r[0]['count'][1])):
        if c['id'] in used:continue
        used.add(c['id'])
        c.update(index=len(extra),seed=14500000+len(extra))
        extra.append((c,y,j))
        if len(extra)>=320:break
    recipes,labels,joints=zip(*extra)
    print('quality',len(results),'kept',len(extra),np.sum([r['count'] for r in recipes],axis=0),round(time.time()-t,1))
    (H/'recipes.json').write_text(json.dumps(recipes,indent=1))
    np.savez(P/'extra.npz',labels=np.float32(labels),ids=[c['id'] for c in recipes],j=np.float32(joints))
