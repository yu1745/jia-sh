"""Separate active movement from near-static segments using reference peaks only for reporting."""
from direct import *
@torch.no_grad()
def main():
    _,p,_=labels(jobs[16:48])
    gt=ev.normalize(p).cpu().numpy()
    peak=p.abs().amax(1).cpu().numpy()
    rows=[]
    for mode in ['static','direct','aux']:
        xs=[]
        for seed in [551,907,177]:
            path=H/f'{mode}{seed}.npz'
            if mode=='static':xs.append(np.zeros_like(gt)[None])
            elif path.exists():xs.append(np.load(path)['p'].reshape(2,32,100,3))
        if len(xs)!=3:continue
        x=np.concatenate(xs)
        for i,k in enumerate(['depth','horizontal','vertical']):
            for label,mask in [('active',peak[:,i]>=.05),('small',peak[:,i]<.05)]:
                if not mask.any():continue
                a=x[:,mask,:,i];b=gt[None,mask,:,i]
                rows.append([mode,k,label,mask.sum(),np.abs(a-b).mean(),np.abs(np.diff(a-b,axis=-1)).mean(),np.abs(a).mean(),np.abs(b).mean()])
    with (H/'movement.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('method axis subset windows mae delta_mae mean_abs_output mean_abs_target'.split());w.writerows(rows)
if __name__=='__main__':main()
