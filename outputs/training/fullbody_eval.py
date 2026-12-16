from fullbody import *
from multiview import target,W,HERE
from rtm_eval import six
from pathlib import Path
import csv
rows=[]
def assess(label,d,A=None):
    R=d['R'].astype(float);p=d['xyz'];new,w=refine(R)
    for mode,r in [('old',R),('fullbody',new)]:
        a=six(p,r);v=speed(r)
        metrics=[label,mode,len(r),v.max(),np.abs(np.diff(v)).mean(),a[-1,5]-a[0,5]]
        if A is not None:
            e=np.rad2deg(np.arccos(np.clip(((A*r).sum((1,2))-1)/2,-1,1)))
            y=abs((a[:,5]-six(p,A)[:,5]+180)%360-180)
            metrics.extend([e.mean(),y.mean(),abs(v-speed(A)).mean(),np.percentile(e,95)])
        rows.append(metrics)
    return new,w
for k in [85,90]:
    root=HERE.parent
    d=np.load(root/f'real{k}.npz')
    r,w=assess(f'real{k}',d)
    a=np.loadtxt(root/f'real{k}.csv',delimiter=',',skiprows=1)
    before=a[:,7].copy()
    a[:,2:8]=six(d['xyz'],r)
    label=root/f'full{k}.csv'
    np.savetxt(label,a,fmt='%.7f',delimiter=',',header=(root/f'real{k}.csv').open().readline().strip(),comments='')
    i,j=(54*30,57*30) if k==85 else (10*30,13*30)
    for v in [before,a[:,7]]:
        print(k,'peak,net,timing',np.round([abs(np.diff(v[i:j])).max(),v[j]-v[i],(i+np.argmin(abs(v[i:j]-v[i]+90)))/30],3))
    assert np.allclose(r[[0,-1]],d['R'][[0,-1]])
    assert np.allclose(np.linalg.det(r),1,atol=.0001)
for path in sorted((W/'test15').glob('*.npz')):
    f,v=map(int,path.stem.split('_'));d=np.load(path)
    assess(path.stem,d,target(15,np.arange(f,f+180),v*np.pi/2)[1])
for k,start,path in [(11,5940,W/'deep11.npz'),(11,4500,W/'check11.npz'),(11,2160,W/'final11.npz')]:
    assess(str(start),np.load(path),target(k,np.arange(start,start+180),0)[1])
for a,b in zip(rows[::2],rows[1::2]):
    print(a[0],np.round(a[3:5]+a[6:],3),np.round(b[3:5]+b[6:],3))
for mode in ('old','fullbody'):
    print(mode,np.mean([r[6:] for r in rows if r[1]==mode and len(r)>6],axis=0))
with open(HERE/'fullbody_metrics.csv','w',newline='') as h:
    writer=csv.writer(h);writer.writerow(['clip','mode','n','peak_deg_per_frame','mean_abs_speed_change','net_yaw','rotation_error','yaw_error','speed_error','rotation_p95']);writer.writerows(rows)
