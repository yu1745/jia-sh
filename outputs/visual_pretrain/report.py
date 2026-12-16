from pathlib import Path
import numpy as np,csv,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'portrait_gpu'))
from metrics import score,norm
methods=['scratch','plain','warm','masked','contrast','joint']
seeds=[551,907,177]
def report():
    results=[];perclip=[];table=[]
    for mode in methods:
        scores=[]
        for seed in seeds:
            f=H/f'{mode}{seed}.npz'
            if not f.exists():continue
            with np.load(f) as d:
                a,b,y=[d[k] for k in ['pred','alt','gt']]
                assert a.shape==b.shape==y.shape==(32,100,17,3)
                mean=score(np.concatenate([a,b]),np.concatenate([y,y]))
                row=[*mean,norm(a-y).mean()*1000,norm(b-y).mean()*1000,norm(a-b).mean()*1000]
                assert np.isfinite(row).all()
                scores.append(row);results.append([mode,seed,*row])
                for i in range(len(y)):
                    perclip.append([mode,seed,i,12 if i<16 else 15,norm(a[i]-y[i]).mean()*1000,norm(b[i]-y[i]).mean()*1000,norm(a[i]-b[i]).mean()*1000])
        if scores:
            arr=np.array(scores)
            table.append([mode,len(scores),arr[:,0].std(),*arr.mean(0)])
            print(mode,len(scores),np.round(arr.mean(0),3))
    fields='joint_mm p95_mm hands_mm feet_mm local_z_mm vel_err_m_s limb_speed_ratio amplitude_ratio tilt_deg peak_tilt_deg original_mm variant_mm disagreement_mm'.split()
    for name,rows,cols in [('runs',results,['method','seed']+fields),('summary',table,['method','runs','sd_mm']+fields),('paired_clips',perclip,'method seed clip vmd original_mm variant_mm disagreement_mm'.split())]:
        with open(H/(name+'.csv'),'w',newline='') as h:
            w=csv.writer(h);w.writerow(cols);w.writerows(rows)
if __name__=='__main__':report()
