"""Build cache-compatible shards from the existing motion plan, no intermediate PNG."""
from stream import render,W,H,P,json,np,time,os
import argparse
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=10000)
    parser.add_argument('--workers',type=int,choices=[1,2,3,4],default=2)
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--plan',type=str,default=str(W/'scale10k/plan.json'))
    args=parser.parse_args()
    assert args.count%100==0 and 0<args.count<=10000
    jobs=json.loads(open(args.plan,encoding='utf-8-sig').read())
    dest=P/'shards';dest.mkdir(exist_ok=True)
    total=0;cursor=0
    while total<args.count:
        f=dest/f's{total//100:03}.json'
        if not f.exists():break
        old=json.loads(f.read_text())
        assert len(old['jobs'])==100 and all(c in jobs[cursor:old['cursor']] for c in old['jobs'])
        cursor=old['cursor'];total+=100
    if total==args.count:print('already complete');return
    start=cursor;before=total
    remaining={};group=[];out=None
    def store(i,frame):
        nonlocal total,cursor,group,out
        if total==args.count:return
        remaining[start+i]=frame
        if len(remaining)>48:raise RuntimeError('One renderer stopped making progress')
        while cursor in remaining and total<args.count:
            a=remaining.pop(cursor);c=jobs[cursor];cursor+=1
            if a is None:continue
            if not group:
                out=np.lib.format.open_memmap(dest/'pending.npy',mode='w+',dtype='uint8',shape=(100,*a.shape))
            out[len(group)]=a
            group.append(c)
            if len(group)==100:
                name=f's{total//100:03}'
                out.flush();out=None
                os.replace(dest/'pending.npy',dest/(name+'.npy'))
                (dest/'pending.tmp').write_text(json.dumps(dict(cursor=cursor,jobs=group)))
                os.replace(dest/'pending.tmp',dest/(name+'.json'))
                total+=100;group=[]
                print('cached',total,cursor,flush=True)
    began=time.perf_counter()
    # The validated manifest gives the exact stopping index for a replay of a known plan.
    prior=W/'scale10k'/f's{args.count//100-1:03}.json'
    end=json.loads(prior.read_text())['cursor'] if args.plan==str(W/'scale10k/plan.json') else len(jobs)
    report=render(jobs[start:end],store,args.workers)
    elapsed=time.perf_counter()-began
    assert total==args.count
    report.update(wall_seconds=elapsed,usable=total-before,usable_fps=(total-before)*100/elapsed,total=total,skipped=cursor-start-total+before)
    if args.compare:
        matches=0
        for k in range(before//100,total//100):
            stem=f's{k:03}'
            assert json.loads((dest/(stem+'.json')).read_text())==json.loads((W/'scale10k'/(stem+'.json')).read_text())
            a,b=[np.load(d/(stem+'.npy'),mmap_mode='r') for d in (dest,W/'scale10k')]
            for x,y in zip(a,b):matches+=int(np.array_equal(x,y))
        report['exact_windows']=matches
    print(report,flush=True)
    (H/'shard_benchmark.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
