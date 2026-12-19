"""Reader and split checks for the unpaired, 8-second V3 motion clips."""
from dance_batch_plan import *
from collections import defaultdict
import argparse,sys,time,shutil

def arrays(job):
    """One FP16 grid, normalized targets and view angles, on CPU, without slow path recomputation."""
    with np.load(location(job,'features'),allow_pickle=False) as a:
        x=a['x']
        y=a['y']
        yaw=a['yaw']
        if x.shape!=(30,84,768) or x.dtype!=np.float16 or y.shape!=(240,) or yaw.shape!=(240,):
            raise ValueError(f"Unexpected feature shape for {job['index']}")
        return x,y,yaw

class DanceDataset:
    """Map-style torch Dataset. Split selection is explicit. Never substitutes missing windows."""
    def __init__(self,split,*,available_only=False):
        if split not in SIZES:raise KeyError(split)
        self.rows=read(OUT/'plan.json')['jobs'][split]
        sizes=feature_sizes(split)
        ready=[j for j in self.rows if sizes.get(j['i'],0)>3870720]
        if not available_only and len(ready)!=len(self.rows):
            raise FileNotFoundError(f'Features incomplete for {split}: {len(ready)}/{len(self.rows)}')
        self.rows=ready
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        import torch
        job=self.rows[index]
        x,y,yaw=arrays(job)
        return dict(x=torch.from_numpy(x),y=torch.from_numpy(y),yaw=torch.from_numpy(yaw),
                    crop=job['bottom']<384,body=job['body'],index=job['index'])
    def preload(self):
        import torch
        x=torch.empty((len(self),30,84,768),dtype=torch.float16)
        y=torch.empty((len(self),240));yaw=torch.empty_like(y);crop=torch.empty(len(self),dtype=torch.bool)
        for i in range(len(self)):
            entry=self[i]
            x[i].copy_(entry['x']);y[i].copy_(entry['y']);yaw[i].copy_(entry['yaw']);crop[i]=entry['crop']
        return x,y,yaw,crop

def inspect_motion(job,meta):
    assert job==meta['job']
    q=meta['quality'][0];p=meta['plan']
    assert q['ok'] and not q['warnings'] and not q['unassigned_frames']
    assert meta['appearance']['body']==job['body'] and job['body'] in ACTORS[job['split']]
    assert p['frames']==240 and p['fps']==30 and p['version']==3 and p['index']==job['index']
    ids=[s['cell'] for s in p['phrases'] if 'cell' in s]
    assert ids==job['cells']
    with np.load(location(job,'motion')) as a:
        z=a['motion'][0]; y=a['roll']
        assert np.isfinite(z).all() and z.shape==(240,87)
        assert np.isfinite(y).all() and y.shape==(240,) and np.max(np.abs(y))<=25.01
        assert hashlib.sha256(z.tobytes()).hexdigest()==meta['motion_hash']
        assert a['support'].shape==(240,6) and np.all(a['support'].any(-1)!=a['air'])
        assert np.allclose(np.diff(a['beat']),p['bpm']/1800)
        return y,a['signed_view'],int(a['air'].sum()),int(np.any(a['support'][:,2:4],axis=1).sum())

def feature_check(job,m,seen):
    path=location(job,'features')
    with np.load(path,allow_pickle=False) as a:
        assert str(a['motion_hash'])==m['motion_hash']
        assert str(a['body'])==job['body'] and bool(a['crop'])==(job['bottom']<384)
        assert float(a['bpm'])==m['plan']['bpm']
        rgb=str(a['rgb_hash'])
        assert len(rgb)==64 and rgb not in seen,'duplicate rendered clip'
        with np.load(location(job,'motion')) as b:
            for k in ('beat','pelvis','knee','support','air'):
                np.testing.assert_array_equal(a[k],b[k].astype(a[k].dtype))
            np.testing.assert_array_equal(a['yaw'],abs(b['signed_view']))
            np.testing.assert_array_equal(a['y'],(b['roll']/25).astype('f'))
        x=a['x']
        assert x.shape==(30,84,768) and x.dtype==np.float16
        assert np.all((x.view('uint16')&0x7c00)!=0x7c00) and np.any(x[0]!=x[-1])
        seen.add(rgb)
    return path.stat().st_size

def audit(features=False,partial=False):
    plan=read(OUT/'plan.json')
    seen=set();renders=set();splits={};all_cells=set();all_pairs=set();actors=set()
    vocab=plan['vocab']
    result=dict(schedule_sha256=digest(plan),seed=plan['seed'],features_checked=features,
                partial=partial,sets=splits)
    for split,total in SIZES.items():
        stats=Counter();groups=Counter();views=Counter();bodies=Counter();tempos=[];bad=Counter()
        combos=set();pairs=set();all_y=[];arms=set();torsos=set();steps=set()
        jobs_in_split=plan['jobs'][split]
        assert len(jobs_in_split)==total
        sizes=feature_sizes(split) if partial and features else {}
        records=[]
        for job in jobs_in_split:
            f=location(job,'score')
            if partial and (not f.exists() or (features and job['i'] not in sizes)):continue
            if not f.exists():raise FileNotFoundError(f)
            meta=read(f)
            assert meta['motion_hash'] not in seen,'duplicate motion'
            y,yaw,n_air,kneel=inspect_motion(job,meta)
            seen.add(meta['motion_hash'])
            if features:stats['feature_bytes']+=feature_check(job,meta,renders)
            for s in meta['plan']['phrases']:
                if 'cell' not in s:continue
                i=s['cell']
                a,b,c=i//391,i//17%23,i%17
                for name,idx in [('steps',a),('torso',b),('arms',c)]:assert vocab[name][idx]==s[name]['op']
                combos.add(i);pairs.add(i//17);arms.add(c);torsos.add(b);steps.add(a)
                visible=min(s['end'],meta['plan']['offset']+240)-max(s['start'],meta['plan']['offset'])
                assert visible>=45
                stats['phrase_occurrences']+=1
                stats['complete_phrases']+=int(s['end']-s['start']==visible)
            stats.update(windows=1,frames=len(y),crop=int(job['bottom']<384),
                         retries=len(meta['rejected']),air_frames=n_air,kneeling_frames=kneel,
                         transition_windows=int(bool(job['bridge'])),motion_bytes=location(job,'motion').stat().st_size)
            bad.update(k for batch in meta['rejected'] for k in batch)
            groups[job['tag']]+=1;bodies[job['body']]+=1;tempos.append(meta['plan']['bpm'])
            all_y.append(y)
            for name,mask in zip(('front','side','back'),[abs(yaw)<60,(abs(yaw)>=60)&(abs(yaw)<120),abs(yaw)>=120]):
                views[name]+=int(mask.sum())
            records.append(dict(window=job['i'],index=job['index'],body=job['body'],tag=job['tag'],
                      bpm=meta['plan']['bpm'],cells=job['cells'],crop_bottom=job['bottom'],
                      bridge=job['bridge'],roll_peak=meta['roll_peak'],hash=meta['motion_hash'],
                      score=str(f.relative_to(ROOT).as_posix()),
                      motion=index_path(location(job,'motion')),
                      features=index_path(location(job,'features'))))
        if not records:continue
        assert not all_pairs & pairs and not all_cells & combos and not actors & set(bodies)
        all_pairs.update(pairs);all_cells.update(combos);actors.update(bodies)
        if not partial:
            assert len(records)==total and pairs==set(plan['parts'][split])
            assert len(combos)==17*len(pairs)
            assert (len(steps),len(torsos),len(arms))==(21,23,17)
            assert set(bodies)==set(ACTORS[split])
            atomic(OUT/f'{split}_index.json',records)
        angles=np.abs(np.stack(all_y))
        splits[split]=dict(counts=stats,styles=groups,bodies=bodies,retry_reasons=bad,view_frames=views,
                            seconds=len(records)*8,bpm=[min(tempos),max(tempos)],
                            unique_combinations=len(combos),unique_pairs=len(pairs),
                            abs_roll_quantiles_deg=np.percentile(angles,[10,50,90,99,100]).round(3).tolist(),
                            neutral_frames=int((angles<1).sum()),strong_frames=int((angles>=12).sum()))
        print(split,len(records),len(combos),'cells',bodies,stats['retries'],'retries',flush=True)
    if not partial:assert len(all_cells)==8211 and len(seen)==4608
    if features:assert len(renders)==len(seen)
    result.update(unique_motions=len(seen),unique_combinations=len(all_cells),unique_renderings=len(renders),
                  remaining_disk_bytes=shutil.disk_usage(CACHE).free)
    atomic(OUT/('partial_audit.json' if partial else ('complete.json' if features else 'motion_audit.json')),result)
    return result

if __name__=='__main__':
    audit('--features' in sys.argv,'--partial' in sys.argv)
