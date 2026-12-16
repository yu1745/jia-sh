"""Only geometry, kinematics and timing. No manual action scores in the filter."""
from corpus import *
from concurrent.futures import ProcessPoolExecutor
from pose_data import recipe,poses,camera,checks,setting

def screen(args):
    k,start,variant=args
    c=recipe(k,start,variant)
    j,sl,q=poses(c)
    z=j[sl]
    if not np.isfinite(z).all():return 'invalid'
    if q[0]>.25 or q[1]>.11 or q[2]>.75:return 'ik'
    # Try fixed views of the same sequence before rejecting a large lateral move.
    rng=np.random.default_rng(c['seed'])
    angles=[None,np.pi/2,-np.pi/2,np.pi]
    if variant:angles=[angles[(variant+i)%4] for i in range(4)]
    for angle in angles:
        if angle is not None:angle+=rng.uniform(-.17,.17)
        if not camera(c,z,angle):continue
        flags=checks(z,c)['flags']
        if not flags:
            c['room']=setting(c)[0]
            c['variant']=variant
            return c
        if set(flags)-{'outside','too_small'}:return flags[0]
    return 'framing'

def block(args):
    return [screen(x) for x in args]

def audit():
    prior=previous_train()
    with ProcessPoolExecutor(5) as pool:
        converted=[k for k in pool.map(convert,prior) if k is not None]
        keys=sorted(allowed|set(converted))
        assert not held.intersection(keys)
        dump(LOG/'sources.json',[c for c in prior if c['id'] in converted])
        rows=[(k,start,0) for k in keys for start in intervals(k)]
        stats=Counter()
        kept=[]
        def batches(items,tag):
            groups=[items[i:i+100] for i in range(0,len(items),100)]
            for j,found in enumerate(pool.map(block,groups)):
                for value in found:
                    if isinstance(value,str):stats[value]+=1
                    else:kept.append(value)
                if j%10==0 or j+1==len(groups):
                    print(tag,j+1,len(groups),len(kept),dict(stats),flush=True)
        batches(rows,'screen')
        # Salvage non-overlapping spans around a rejected cut or inactive tail.
        occupied=defaultdict(set)
        for c in kept:occupied[c['id']].add(c['start'])
        retry=[]
        for k in keys:
            for lo,hi in available(k):
                for b in sorted(t for t in occupied[k] if lo<=t<hi)+[hi]:
                    if b-lo>=240:
                        rem=(b-lo)%240
                        retry.extend((k,j,4) for j in range(lo+rem//6,b-239,240))
                    lo=b+240
        batches(retry,'recheck')
    used=defaultdict(set)
    for k,v in original.items():used[k].update(v)
    for c in kept:
        k=c['id'];start=c['start']
        assert all(abs(start-t)>=240 for t in used[k])
        used[k].add(start)
    dump(LOG/'screened.json',kept)
    dump(LOG/'quality.json',dict(attempted=len(rows),retry=len(retry),kept=len(kept),reasons=stats))
if __name__=='__main__':audit()
