from pathlib import Path
import numpy as np,csv,json
H=Path(__file__).resolve().parent
SEEDS=[551,907,177]
BASE=['plain','masked','warm','contrast','joint']
METHODS=BASE+['heat','foreground','global','parts','combined']
L=[9,10,15,16]
def norm(a):return np.linalg.norm(a,axis=-1)
def source(tag,seed):
    return (H.parent/'visual_pretrain' if tag in BASE else H)/f'{tag}{seed}.npz'
def load(tag,seed):
    with np.load(source(tag,seed)) as d:
        return np.stack([d['pred'],d['alt']]),d['gt']
def swap(p,y,i):
    a=norm(p[...,i:i+2,:]-y[...,i:i+2,:]).mean(-1)
    b=norm(p[...,i:i+2,:]-y[...,i:i+2,:][...,::-1,:]).mean(-1)
    return [(b<a).mean()*100,np.maximum(a-b,0).mean()*1000]
def measure(p,y):
    err=norm(p-y)*1000
    e=err[...,L]
    movement=lambda x:norm(x[...,L,:]-x[...,L,:].mean(-3,keepdims=True)).mean()
    return np.array([err.mean(),e[...,:2].mean(),e[...,2:].mean(),*e.mean((0,1,2)),np.percentile(e[...,:2],95),np.percentile(e[...,2:],95),*swap(p,y,9),*swap(p,y,15),movement(p)/movement(y),norm(np.diff(p[...,L,:]-y[...,L,:],axis=-3)).mean()*30,norm(p[0,...,L,:]-p[1,...,L,:]).mean()*1000])
def save(name,cols,rows):
    with open(H/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow(cols.split());w.writerows(rows)
def main():
    cols='all_mm hands_mm feet_mm left_hand right_hand left_foot right_foot hand_p95 foot_p95 hand_swap_pct hand_swap_gain_mm foot_swap_pct foot_swap_gain_mm amplitude_ratio velocity_error_m_s view_disagreement_mm'
    runs=[];means=[];curves=[];tracks={};byclip=[]
    ref=load('warm',551)[1]
    for tag in METHODS:
        series=[]
        for seed in SEEDS:
            if not source(tag,seed).exists():continue
            p,y=load(tag,seed)
            assert np.allclose(y,ref) and np.isfinite(p).all()
            r=measure(p,y)
            runs.append([tag,seed,*r]);series.append(r)
            e=norm(p-y)*1000
            e=e[...,L].reshape(2,32,100,2,2).mean((0,2,4))
            tracks[tag,seed]=e
            for i,(a,b) in enumerate(e):byclip.append([tag,seed,i,12 if i<16 else 15,a,b])
        if series:
            sd=np.std(series,0);av=np.mean(series,0)
            means.append([tag,len(series),sd[1],sd[2],*av])
            print(tag,len(series),np.round(av[:7],2),np.round(av[9:13],1))
    for base,new in [('masked','foreground'),('warm','heat'),('heat','global'),('heat','parts'),('global','combined'),('heat','combined'),('warm','parts'),('warm','combined')]:
        if not all((tag,k) in tracks for tag in [base,new] for k in SEEDS):continue
        d=np.stack([tracks[new,k]-tracks[base,k] for k in SEEDS])
        for j,part in enumerate(['hands','feet']):
            x=d[:,:,j]
            curves.append([base,new,part,x.mean(),x[:,:16].mean(),x[:,16:].mean(),*(x.mean(1)),(x.mean(0)<0).sum()])
    save('runs','method seed '+cols,runs)
    save('summary','method seeds sd_hands sd_feet '+cols,means)
    save('clips','method seed clip vmd hands_mm feet_mm',byclip)
    save('changes','base method part delta_mm vmd12 vmd15 seed551 seed907 seed177 improved_clips',curves)
if __name__=='__main__':main()

