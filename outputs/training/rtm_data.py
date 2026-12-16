from pathlib import Path
import numpy as np,json,csv
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
ids=[1,3,12,420,3330,6780]
def read(n):
 a=np.load(W/f'rtm_{n}.npz')
 return dict(zip(a['files'],a['keypoints']))
def crop(u):
 return (u[:,:34].reshape(-1,17,2)-u[:,None,34:36])/u[:,None,36:]*224+112
def fetch():
 r={**read('rocket_rgb'),**read('extra_rgb')}
 clips={}
 for k in ids:
    c=np.load(W/(f'rocket_{k}_cache.npz' if k<20 else f'new_{k}_cache.npz'))
    f=c['frames']
    z=np.stack([r[f'{min(k,12)}_{j}.jpg'] for j in f])
    clips[k]=(c['xy'],z,c['features'],f)
 return clips
def analyze(u,z):
 gt=crop(u)
 d=np.linalg.norm(gt-z[:,:,:2],axis=2)
 return d[:,5:].reshape(-1,6,2),z[:,5:,2].reshape(-1,6,2)
if __name__=='__main__':
 clips=fetch()
 d,s=[np.concatenate(x,0) for x in zip(*(analyze(*clips[k][:2]) for k in ids[2:]))]
 with (H/'joint_errors.csv').open('w',newline='') as h:
    writer=csv.writer(h);writer.writerow(['joint','mean_px','median_px','p95_px','mean_score','score_error_pearson','low_score_quartile_error','high_score_quartile_error'])
    for j,key in enumerate(['shoulder','elbow','wrist','hip','knee','ankle']):
        a=d[:,j].flatten();b=s[:,j].flatten()
        row=[a.mean(),np.median(a),np.quantile(a,.95),b.mean(),np.corrcoef(a,b)[0,1],a[b<=np.quantile(b,.25)].mean(),a[b>=np.quantile(b,.75)].mean()]
        print(key,np.round(row,3));writer.writerow([key,*row])
 for k,(u,z,v,f) in clips.items():
    d,s=analyze(u,z)
    print(k,d.mean((0,2)).round(2),np.linalg.norm((crop(u)-z[:,:,:2])[:,11:13].mean(1),axis=1).mean())
 folder=W/'variations/1_1385_30'
 gt=json.loads((folder/'pose.json').read_text())
 r=read('variations')
 with (H/'outfit_errors.csv').open('w',newline='') as h:
    writer=csv.writer(h);writer.writerow(['variant','shoulder','elbow','wrist','hip','knee','ankle'])
    for key in sorted({p.split('/')[0] for p in r}):
        rows=[(gt[key[:2]+'_'+Path(p).stem],r[p]) for p in r if p.startswith(key+'/')]
        d,s=analyze(*[np.array(t) for t in zip(*rows)])
        writer.writerow([key,*d.mean((0,2))])
