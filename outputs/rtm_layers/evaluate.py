"""Use the same frames, grouped by source dance for pairing and uncertainty."""
import numpy as np,json,csv,sys
from pathlib import Path
H=Path(__file__).resolve().parent;P=H.parents[1]/'work/rtm_layers'
def save(name,rows):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def angle(r,s):
    return np.rad2deg(np.arccos(np.clip(((r*s).sum((-2,-1))-1)*.5,-1,1)))
def yaw(r):return -np.degrees(np.arctan2(r[...,0,2],r[...,2,2]))
def wrap(a):return (a+180)%360-180
def diff(r):return r[:,1:]@r[:,:-1].swapaxes(-1,-2)
def measures(y,t):
    a=y[:,:,3:].astype('d').reshape(*y.shape[:2],3,3)
    b=t[:,:,3:12].astype('d').reshape(*y.shape[:2],3,3)
    e=abs(wrap(yaw(a)-yaw(b)))
    step=np.pad(angle(diff(a),diff(b)),((0,0),(1,0)),constant_values=np.nan)
    p=abs(y[:,:,:3]-t[:,:,:3])*1000
    return dict(rot=angle(a,b),yaw=e,step=step,over90=(e>90)*100.,depth=p[:,:,2],lr=p[:,:,0],up=p[:,:,1])

def masks(t,meta):
    a=abs(yaw(t[:,:,3:12].reshape(*t.shape[:2],3,3)))
    b=t[:,:,12]
    crop=np.broadcast_to(np.array([c['crop'] for c in meta])[:,None],a.shape)
    bend=(b>=30)&(b<=110)
    side=(a>=60)&(a<=120)
    return dict(full=~crop,normal=~crop&(a<45)&(abs(b)<20),side=~crop&side,
                bend=~crop&bend,deep=~crop&bend&(b>=45),both=~crop&side&bend,crop=crop,
                natural=~crop&np.array([c['kind']=='natural' for c in meta])[:,None])
def original(meta):
    # Historical pure-keypoint orientation head, evaluated at its native 4-frame interval.
    path=P/'original.npy'
    if path.exists():return np.load(path)
    import torch
    sys.path.append(str(H.parent/'training'))
    from multiview import load,dt
    jobs=json.loads((H/'jobs.json').read_text())
    rays=[];scores=[]
    for r in meta:
        c=jobs[r['i']]
        d=np.load(P/('crop' if r['crop'] else 'full')/f"{r['i']}.npz")
        z=d['z']
        box=(d['crops']-[54,96,0])/192*(np.tan(np.deg2rad(c['fov']/2))/np.tan(np.deg2rad(17)))+[.5,.5,0]
        rays.append(dt.ray(z[:,:,:2],box));scores.append(z[:,:,2])
    with torch.inference_mode():
        torch.set_num_threads(3)
        p=load('pose')(torch.tensor(np.stack(rays),dtype=torch.float32),torch.tensor(np.stack(scores)),None)[0]
        r=dt.rotation(p[:,:,:6]).flatten(2).numpy()
    out=np.concatenate([np.full((*r.shape[:2],3),np.nan),r],2)
    np.save(path,out);return out
def evaluate(seeds):
    meta=[c for c in json.loads((H/'meta.json').read_text()) if c['role']=='test']
    ids=np.array([c['id'] for c in meta])
    t=np.load(P/'truth.npy')[[c['i'] for c in meta]]
    groups=masks(t,meta);rows=[];single=[];paired=[]
    per={};depth_check=[]
    for mode in ['old','A','B','C','D']:
        runs={};key=(0,) if mode=='old' else seeds
        for seed in key:
            p=original(meta) if mode=='old' else np.load(H/f'{mode}{seed}.npy')
            assert p.shape[:2]==t.shape[:2] and np.isfinite(p[:,:,3:]).all()
            vals=measures(p,t)
            if mode!='old':
                m=groups['full']
                depth_check.append(dict(model=mode,seed=seed,pred_mean_abs_mm=abs(p[:,:,2][m]).mean()*1000,
                                        true_mean_abs_mm=abs(t[:,:,2][m]).mean()*1000,mean_abs_error_mm=vals['depth'][m].mean()))
            runs[seed]=vals
            for name,m in groups.items():
                single.append(dict(model=mode,seed=seed,group=name,**{k:np.nanmean(v[m]) if np.isfinite(v[m]).any() else np.nan for k,v in vals.items()}))
        for name,m in groups.items():
            idx=np.broadcast_to(ids[:,None],m.shape)[m];unq,ix=np.unique(idx,return_inverse=True)
            out=dict(model=mode,group=name,frames=m.sum(),dances=len(unq))
            for k in vals:
                v=np.mean([v[k][m] for v in runs.values()],axis=0)
                out[k]=np.nanmean(v) if np.isfinite(v).any() else np.nan
                per[mode,name,k]=v
                if mode in 'BCD' and k in ('rot','yaw','step','depth'):
                    d=v-per['A',name,k]
                    total=np.bincount(ix,weights=np.nan_to_num(d),minlength=len(unq))
                    n=np.bincount(ix,weights=np.isfinite(d),minlength=len(unq))
                    samples=np.random.default_rng(413).integers(len(unq),size=(10000,len(unq)))
                    boot=total[samples].sum(1)/n[samples].sum(1)
                    lo,hi=np.percentile(boot,[2.5,97.5])
                    paired.append(dict(model=mode,group=name,metric=k,diff=np.nanmean(d),lo=lo,hi=hi,wins=int(sum(total<0)),dances=len(unq)))
            rows.append(out)
            if name in ('full','normal','side','bend','crop'):
                print(mode,name,np.round([out[k] for k in ['rot','yaw','step','depth']],2))
    save('summary.csv',rows);save('seeds.csv',single);save('paired.csv',paired)
    save('depth_check.csv',depth_check)

def real():
    rows=[]
    for clip,win in [('real90',[(10,13),(76,79)]),('real85',[(54,57)]),('new',[(105,108)]),('legs',[(262,263)])]:
        data=np.load(H/f'{clip}_rot.npz')
        for m in 'ABCD':
            r=data[m];y=yaw(r);dy=wrap(np.diff(y))
            for s,e in win:
                a=dy[s*30:e*30]
                rows.append(dict(clip=clip,model=m,seed=int(data[m+'_seed']),begin=s,end=e,net=np.sum(a),peak=np.max(abs(a)),whole_p99=np.nanpercentile(abs(dy),99),whole_over45=np.sum(abs(dy)>45)))
    save('real_turns.csv',rows)
if __name__=='__main__':
    if 'real' in sys.argv:real()
    else:evaluate([203] if 'first' in sys.argv else [203,517,941])
