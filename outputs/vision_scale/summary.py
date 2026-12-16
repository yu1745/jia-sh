import numpy as np,json,csv,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work/scale'
jobs=json.loads((H/'manifest.json').read_text())
assert len(set(c['seed'] for c in jobs))==len(jobs)
for c in jobs:
    p=W/str(c['seed'])
    with np.load(p.with_suffix('.npz')) as a:
        assert len(a['frames'])==25 and np.isfinite(a['features']).all() and np.isfinite(a['z']).all()
        xy=a['xy'][:,:34].reshape(-1,17,2)
        c['partial']=int(((xy[:,:,1]>a['edge'])|(xy[:,:,1]<0)|(xy[:,:,0]>1)|(xy[:,:,0]<0)).any())
for i,c in enumerate([next(c for c in jobs if c['bg']==bg and c['cut']==None and not c['partial'] and c['id']==12) for bg in ['studio','hall','park']]+[next(c for c in jobs if c['id']==12 and c['cut']!=None and c['partial'])]):
    shutil.copyfile(W/(str(c['seed'])+'.jpg'),H/f'example{i}.jpg')
m=np.genfromtxt(H/'metrics.csv',delimiter=',',names=True)
a=np.genfromtxt(H/'clips.csv',delimiter=',',names=True)
partial=np.isin(a['clip'],[c['seed'] for c in jobs if c['partial']])
out=[]
for n in [4500,1800,3600,7200]:
    for s in ([0] if n==4500 else [1600,3200]):
        g=m[(m['frames']==n)&(m['step']==s)]
        if len(g)==0:continue
        row=[n,s,len(g),g['depth_mm'].mean(),g['depth_mm'].std(),g['rot_deg'].mean(),g['joint_mm'].mean()]
        keep=(a['frames']==n)&(a['step']==s)
        for mask in [~partial,partial,a['static_mm']>=150,a['static_mm']<150]:
            v=a[keep&mask]
            row+=[len(v)//len(g),v['depth_mm'].mean(),v['static_mm'].mean()]
        print(np.round(row,1));out.append(row)
with open(H/'summary.csv','w',newline='') as h:
    writer=csv.writer(h);writer.writerow('frames steps runs depth_mm sd_mm rotation_deg joint_mm'.split()+[k+'_'+v for k in ['visible','partial','moving','small'] for v in ['n','depth_mm','static_mm']]);writer.writerows(out)
