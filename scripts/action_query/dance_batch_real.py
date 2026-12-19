"""Evaluate the three-seed GridRoll ensembles on shared frozen real-video grids."""
from dance_batch_fit import GridRoll, pred, at, checkpoint, torch, seeds, np
from real_clips import real_grid
from dance_batch_plan import OUT, digest, read, atomic
from scale_real import keys, merge, out, extract
import argparse

@torch.inference_mode()
def compare():
    destination=out/'real_dance'
    destination.mkdir(parents=True,exist_ok=True)
    config=digest([read(OUT/'plan.json'),read(OUT/'encoder.json'),'trial-v1'])
    models={}
    for tag in ('F','old','dance'):
        models[tag]=[]
        for seed in seeds:
            p=at('F',seed) if tag=='F' else checkpoint(tag,seed,4)
            src=torch.load(p,map_location='cpu',weights_only=True)
            if tag!='F' and src['hash']!=config:
                raise RuntimeError(f'Checkpoint for a different schedule: {p}')
            m=GridRoll()
            m.load_state_dict(src if tag=='F' else src['model'])
            models[tag].append(m.eval().cuda())
    stats={}
    for key in keys:
        with np.load(real_grid(key),allow_pickle=False) as data:
            x=torch.from_numpy(data['x']).cuda()
            starts,n=data['starts'],int(data['n'])
        assert x.shape==(len(starts),30,84,768)
        assert starts[0]==0 and starts[-1]+240==n
        estimates=[]
        for ensemble in models.values():
            windows=np.mean([pred(m,x).cpu().numpy()*25 for m in ensemble],axis=0)
            estimates.append(merge(windows,starts,n))
        ref,control,dance=estimates
        assert np.isfinite(estimates).all() and np.max(np.abs(estimates))<=25.001
        prev=np.loadtxt(out/'real_mix'/f'{key}.csv',skiprows=1,delimiter=',')[:,-1]
        assert len(ref)==len(prev) and np.mean(np.abs(ref-prev))<.05
        delta=np.abs(dance-ref)
        stats[key]=dict(frames=n,windows=len(starts),baseline_mae_to_archive=float(np.mean(abs(prev-ref))),
                        mean_change_deg=float(delta.mean()),p95_change_deg=float(np.percentile(delta,95)),
                        peak_s=float(delta.argmax()/30),peak_deg=float(delta.max()))
        tmp=destination/f'{key}.partial.csv'
        np.savetxt(tmp,np.column_stack([np.arange(n)/30,*estimates]),header='seconds,F,old,dance',
                   comments='',delimiter=',',fmt='%.7f')
        tmp.replace(destination/f'{key}.csv')
        print(key,stats[key],flush=True)
    atomic(destination/'inference.json',dict(run=OUT.name,seeds=list(seeds),steps=1024,checkpoint_hash=config,
                                            videos=stats))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--extract-missing',action='store_true')
    torch.set_num_threads(3)
    if args.parse_args().extract_missing:extract()
    compare()
