from clips import *
import csv
def tilt(j):
    u=j[:,:,5:7].mean(2)-j[:,:,11:13].mean(2)
    return np.rad2deg(np.arctan2(np.linalg.norm(u[:,:,[0,2]],axis=-1),u[:,:,1]))
def norm(x):return np.linalg.norm(x,axis=-1)
def score(a,b):
    e=norm(a-b)*1000
    v=np.diff(a,axis=1)*30;w=np.diff(b,axis=1)*30
    peak=lambda x:tilt(x).max(1)
    limbs=[9,10,15,16]
    amplitude=lambda x:norm(x[:,:,limbs]-x[:,:,limbs].mean(1,keepdims=True)).mean()
    return [e.mean(),np.percentile(e,95),e[:,:,9:11].mean(),e[:,:,15:17].mean(),abs(a[:,:,:,2]-b[:,:,:,2]).mean()*1000,
        norm(v-w).mean(),norm(v[:,:,limbs]).mean()/norm(w[:,:,limbs]).mean(),amplitude(a)/amplitude(b),abs(tilt(a)-tilt(b)).mean(),abs(peak(a)-peak(b)).mean()]
def main():
    rows=[];names='joint_mm p95_mm hands_mm feet_mm local_z_mm vel_err_m_s limb_speed_ratio amplitude_ratio tilt_deg peak_tilt_deg'.split()
    for method in ['plain','lift','warm']:
        for seed in [551,907,177]:
            path=H/f'{method}{seed}.npz'
            if not path.exists():continue
            data=np.load(path);a,b=data['pred'],data['gt']
            assert a.shape==(32,100,17,3) and np.isfinite(a).all()
            row=[method,seed,*score(a,b)]
            rows.append(row)
        s=[r[2:] for r in rows if r[0]==method]
        if s:print(method,len(s),np.round(np.mean(s,0),3),np.round(np.std(s,0),3))
    for m in ['plain','lift','warm']:
        group=[r for r in rows if r[0]==m]
        if len(group)==3:
            preds=np.stack([np.load(H/f'{m}{r[1]}.npz')['pred'] for r in group])
            e=norm(preds-b).mean((0,2,3))
            with open(H/(m+'_clips.csv'),'w',newline='') as h:
                w=csv.writer(h);w.writerow(['vmd','clip','start','joint_mm'])
                for c,d in zip(jobs[16:48],e):w.writerow([c['id'],c['seed'],c['start'],float(1000*d)])
    with open(H/'scores.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['model','seed']+names);w.writerows(rows)
if __name__=='__main__':main()

