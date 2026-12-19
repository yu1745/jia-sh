"""Production choreography workers. Save compact, replayable single-window scores."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from dance_batch_plan import *
from pathlib import Path
import argparse,sys,subprocess,time,shutil,copy,traceback
import dance_score as dance
from primitive_stream import rand
from dance_matrix import cell_plan
from scipy.spatial.transform import Rotation

def compose(job,plan,records,attempt):
    i=job['index'];bpm=job['bpm']
    seed=job['seed']
    cfg=dance.appearance(seed+attempt*53707,i)
    cfg.update(body=job['body'],theta=job['theta'])
    breaks={1:job['bridge']} if job['bridge'] else {}
    if job['bridge'] and round(2*14400/bpm)-round(14400/bpm)<dance.v2.shortest(job['bridge']):
        bpm=100 if job['bridge']=='sit_back' else 120
    p=dance.score(seed,i,'fusion',bpm=bpm,attempt=attempt,breaks=breaks,
                  eights=3 if breaks else None)
    p['frames']=240
    # Center excerpts with bounded jitter. Even at extreme tempi both edge
    # phrases retain substantial motion and a whole transition remains visible.
    extra=p['phrases'][-1]['end']-p['frames']
    radius=min(9,max(0,p['phrases'][0]['end']-round(extra/2)-45))
    p['offset']=int(np.clip(round(extra/2)+rand(seed,i,'cropbeat').integers(-radius,radius+1),0,extra))
    phrases=[s for s in p['phrases'] if 'break_pose' not in s]
    assert len(phrases)==len(job['cells'])
    for j,(cell,phrase) in enumerate(zip(job['cells'],phrases)):
        spec=records[cell]
        assert spec['index']==cell and spec['attempt'] is not None
        if job['tag']=='coverage' and attempt<4:
            base=cell_plan(spec)['phrases'][0]
            for lane in dance.LANES:phrase[lane]=base[lane]
        else:
            for lane,op in zip(('steps','torso','arms'),spec['ops']):
                phrase[lane]['op']=op
            dance.phrasing(phrase,bpm)
            if attempt>=4:
                for lane in dance.LANES:
                    phrase[lane]['strength']*=.86
                phrase['arms'].update(double=False,inward=0.)
                phrase['steps']['lift']=0.
                phrase['torso'].update(drop=0.,reach=0.,isolation=0.)
        phrase['cell']=cell
        assert cell//17 in plan['parts'][job['split']]
        use=min(phrase['end'],p['offset']+240)-max(p['offset'],phrase['start'])
        assert use>=45,use
    p['source']=job['tag']
    return dance.compile_plan(p,cfg,False)

def solve(job,plan,records):
    errors=[]
    for attempt in range(32):
        row=compose(job,plan,records,attempt)
        q=row['quality'][0]
        if q['ok'] and not q['warnings'] and q['unassigned_frames']==0:break
        errors.append(q['reasons']+q['warnings'])
    else:raise ValueError((job,errors))
    return pack(job,row,errors)

def pack(job,row,errors):
    assert row['quality'][0]['ok'] and not row['quality'][0]['warnings']
    labels=row['labels'][0]
    z=row['motion'][0]
    assert z.shape==(240,87) and np.isfinite(z).all()
    assert all(len(a)==240 and np.isfinite(a).all() for a in labels.values())
    assert np.abs(labels['roll']).max()<=25.01
    axis=Rotation.from_quat(z[:,13:17]*dance.FLIP).as_matrix()[:,:,0]
    signed_view=(np.degrees(np.arctan2(-axis[:,2],axis[:,0])-job['theta'])+180)%360-180
    support=np.stack([np.isfinite(row['contacts'][k][0,:,0]) for k in dance.gate.JOINTS],axis=-1)
    air=row['contacts']['air'][0]
    assert np.all(support.any(axis=1)!=air)
    meta=dict(job=job,plan=row['plan'],appearance=row['appearance'],quality=row['quality'],
              rejected=errors,motion_hash=hashlib.sha256(z.tobytes()).hexdigest(),
              roll_peak=float(np.max(abs(labels['roll']))),roll_rms=float(np.mean(labels['roll']**2)**.5),
              view=float(abs(signed_view).mean()))
    payload=dict(motion=row['motion'],shadows=row['shadows'],support=support,air=air,
                 signed_view=signed_view.astype('f'),**labels)
    return meta,payload

def restore(job,score):
    desc=read(score)
    if job!=desc['job']:raise ValueError(f'Wrong score at {score}')
    row=dance.compile_plan(desc['plan'],desc['appearance'])
    meta,payload=pack(job,row,desc['rejected'])
    if desc['motion_hash']!=meta['motion_hash']:raise RuntimeError(f'Replay changed: {score}')
    return desc,payload

def build(part,workers,limit):
    plan=read(OUT/'plan.json');records=None
    CACHE.mkdir(parents=True,exist_ok=True)
    assert all(tuple(plan['vocab'][k])==dance.vocab('fusion',k) for k in dance.LANES)
    queue=list(jobs(plan))[:limit][part::workers]
    t=time.monotonic();done=0;bad=0;retries=Counter()
    for j,job in enumerate(queue):
        path=location(job,'motion')
        score=location(job,'score')
        if not (path.exists() and score.exists()):
            try:
                if shutil.disk_usage(CACHE).free<RESERVE+5_000_000:raise OSError('Cache disk reserve')
                if score.is_file():
                    meta,payload=restore(job,score)
                else:
                    if records is None:records=read(SRC/'cells.json')
                    meta,payload=solve(job,plan,records)
                retries.update(v for codes in meta['rejected'] for v in codes)
                path.parent.mkdir(exist_ok=True,parents=True)
                tmp=path.with_suffix('.partial.npz')
                np.savez(tmp,**payload)
                tmp.replace(path)
                if not score.exists():atomic(score,meta)
                failed=OUT/'failures'/f"{job['index']}.json"
                if failed.exists():failed.replace(OUT/'failures'/f"{job['index']}.resolved")
            except OSError:raise
            except Exception:
                detail=traceback.format_exc()
                print(job['split'],job['i'],detail[-600:],flush=True)
                atomic(OUT/'failures'/f"{job['index']}.json",dict(job=job,error=detail))
                bad+=1
                if bad>6:raise
                continue
        done+=1
        if done%32==0 or j+1==len(queue) or done==1:
            stat=dict(part=part,done=done,failed=bad,total=len(queue),seconds=round(time.monotonic()-t,1),
                      retry_reasons=retries)
            atomic(OUT/f'motion_worker_{part}.json',stat)
            if done%256==0 or done==1 or j+1==len(queue):print(stat,flush=True)
    if bad:raise ValueError(f'{bad} missing samples in worker {part}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    parser.add_argument('--part',type=int)
    parser.add_argument('--limit',type=int,default=sum(SIZES.values()))
    args=parser.parse_args()
    if args.part is not None:build(args.part,args.workers,args.limit)
    else:
        procs=[subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--part',str(p),
                        '--workers',str(args.workers),'--limit',str(args.limit)],
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) for p in range(args.workers)]
        codes=[p.wait() for p in procs]
        if any(codes):raise RuntimeError(codes)
