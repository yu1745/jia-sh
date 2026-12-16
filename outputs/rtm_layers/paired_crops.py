"""Extend the paired training set, keeping the previous crop benchmark untouched."""
from extract import Extract,write,P,H,time,json,sys,np
if __name__=='__main__':
    ext=Extract()
    root=P/'lower';root.mkdir(exist_ok=True)
    jobs=json.loads((H/'jobs.json').read_text())
    # Reserve the strongest new fixed cut for a separate, untouched stress test.
    todo=[i for i,c in enumerate(jobs) if c['role']!='train']
    todo+=[i for i,c in enumerate(jobs) if c['role']=='train' and i%5!=0]
    start=time.time()
    part=int(sys.argv[1])
    for j,i in enumerate(todo[part::2]):
        dst=root/f'{i}.npz'
        if dst.exists():continue
        h=int(np.random.default_rng(i+411).choice([100,108,116,124,132,140])) if jobs[i]['role']=='train' else 100
        ims=np.load(P/f'frames/{i}.npy')[:,:h,:,::-1].copy()
        r=ext(ims);r['height']=h
        write(dst,r)
        if j%100==0:print(part,j,i,round(time.time()-start,1),flush=True)
