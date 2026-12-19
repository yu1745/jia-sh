"""Native indoor render -> original frozen ViT-B/16 -> 30x84x768 FP16, no video spool."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from primitive_bank import torch,cv2,draw,Selected,encoder,encode,replay
from dance_batch_plan import *
from concurrent.futures import ThreadPoolExecutor
import argparse,shutil,time,sys

def inputs(job):
    desc=read(location(job,'score'))
    assert desc['job']==job and desc['quality'][0]['ok'] and not desc['quality'][0]['warnings']
    with np.load(location(job,'motion')) as a:
        motion=a['motion']
        assert hashlib.sha256(motion[0].tobytes()).hexdigest()==desc['motion_hash']
        labels={k:a[k] for k in ('pelvis','hands','feet','head','knees','roll','pitch','knee','beat','twist','shoulder_roll')}
        row=dict(appearance=desc['appearance'],labels=[labels],motion=motion,shadows=a['shadows'])
        meta=dict(y=(labels['roll']/25).astype('f'),yaw=abs(a['signed_view']),crop=job['bottom']<384,
                  body=job['body'],support=a['support'],air=a['air'],bpm=desc['plan']['bpm'],
                  beat=labels['beat'].astype('f'),knee=labels['knee'].astype('f'),
                  pelvis=labels['pelvis'].astype('f'),motion_hash=desc['motion_hash'])
    return row,meta,desc

def raster(ren,job,verify=False):
    row,meta,desc=inputs(job)
    if verify:
        again=replay(desc)
        np.testing.assert_array_equal(again['motion'],row['motion'])
        for key,x in row['labels'][0].items():
            np.testing.assert_array_equal(x,again['labels'][0][key])
    rgb=np.concatenate(list(draw(ren,row,bottom=job['bottom'])))
    assert rgb.shape==(60,384,224,3) and rgb.dtype==np.uint8
    meta['rgb_hash']=hashlib.sha256(rgb.tobytes()).hexdigest()
    return rgb,meta

def sheet(ren,queue,prefix,verify):
    pics=[];desc=[]
    for job in queue:
        rgb,meta=raster(ren,job,verify)
        group=[]
        for t in (3,10,17,25,33,40,47,56):
            frame=cv2.resize(rgb[t],(117,201),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
            cv2.rectangle(frame,(0,0),(116,17),(39,40,42),-1)
            cv2.putText(frame,f"{job['split'][0]}{job['i']} {25*meta['y'][t*4]:+.1f}",(4,13),0,.41,(86,240,226),1,cv2.LINE_AA)
            group.append(frame)
        pics.append(np.hstack(group));desc.append(job)
    assert cv2.imwrite(str(OUT/(prefix+'.jpg')),np.vstack(pics))
    atomic(OUT/(prefix+'_ids.json'),desc)

def audit(ren,queue):
    rng=np.random.default_rng(814412)
    selection=[]
    for split,n in [('train',9),('dev',2),('test',2)]:
        ready=[j for j in queue if j['split']==split and location(j,'score').exists()]
        if len(ready)<n:raise RuntimeError('Not enough solved motions to review')
        selection.extend(rng.choice(ready,n,replace=False))
    sheet(ren,selection,'pilot',True)
    print('pilot replayed and rendered',len(selection),flush=True)

def encode_save(e,job,rgb,meta):
    x=encode(e,rgb[None])[0]
    assert x.shape==(30,84,768) and x.dtype==np.float16
    assert np.isfinite(x).all() and np.max(np.abs(x))>.05
    f=location(job,'features')
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.partial.npz')
    np.savez(tmp,x=x,**meta)
    tmp.replace(f)
    return f.stat().st_size

def build(ren,queue,limit):
    start=time.monotonic()
    size=0;counts=Counter();waiting=[]
    sizes={split:feature_sizes(split) for split in SIZES}
    for j in queue[:limit]:
        length=sizes[j['split']].get(j['i'],0)
        if length>3870720:
            counts[j['split']]+=1;size+=length
        else:waiting.append(j)
    if not waiting:print('Already cached',counts);return
    CACHE.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(CACHE).free<len(waiting)*3_900_000+RESERVE:
        raise OSError('Not enough free space for this many windows with the 10 GiB reserve.')
    e=encoder()
    w=ROOT/'work/jepa/model.safetensors'
    state={'model':str(w.relative_to(ROOT)),'weight_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),
           'shape':[30,84,768],'dtype':'float16','frames':240,'stride':4,'device':torch.cuda.get_device_name()}
    if (OUT/'encoder.json').exists():
        assert read(OUT/'encoder.json')['weight_sha256']==state['weight_sha256']
    else:atomic(OUT/'encoder.json',state)
    base=sum(counts.values());launch=time.monotonic()
    def commit(result,j):
        nonlocal size
        size+=result.result();counts[j['split']]+=1
        n=sum(counts.values())
        if n%16==0 or n-base in (1,5,10) or n==limit:
            dt=time.monotonic()-launch
            free=shutil.disk_usage(CACHE).free
            stat=dict(done=n,total=limit,counts=counts,bytes=size,free=free,elapsed=round(time.monotonic()-start,2),
                      rate=round((n-base)/dt,3),eta_seconds=int((limit-n)*dt/(n-base)),
                      vram_max_mib=round(torch.cuda.max_memory_reserved()/2**20),updated=time.time())
            atomic(OUT/'progress.json',stat)
            if n%128==0 or n-base in (1,10) or n==limit:print(stat,flush=True)
            if free<RESERVE+120_000_000:raise OSError('Disk reserve reached, resume later.')
    previous=None
    with ThreadPoolExecutor(max_workers=1) as compute:
        for j in waiting:
            # The CPU workers fill the queue ahead of the renderer. Skip no samples.
            t0=time.monotonic()
            while not location(j,'score').is_file():
                if time.monotonic()-t0>60:raise RuntimeError(f"Unsolved sample {j['index']}")
                time.sleep(.25)
            rgb,meta=raster(ren,j)
            if previous is not None:commit(*previous)
            previous=compute.submit(encode_save,e,j,rgb,meta),j
        if previous is not None:commit(*previous)
    print('complete',counts,time.monotonic()-start,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--review',action='store_true')
    parser.add_argument('--limit',type=int,default=sum(SIZES.values()))
    args=parser.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    queue=list(jobs(read(OUT/'plan.json')))
    ren=Selected(indoor=True)
    try:
        if args.pilot:audit(ren,queue)
        elif args.review:
            rng=np.random.default_rng(892516)
            sample=list(rng.choice(queue,12,replace=False))
            sheet(ren,sample,'random',True)
            special=[next(j for j in queue if j['bridge']==b) for b in sorted({s['bridge'] for s in queue if s['bridge']})]
            sheet(ren,special,'transitions',True)
        else:build(ren,queue,args.limit)
    finally:ren.close()
