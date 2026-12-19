from pathlib import Path
import numpy as np,json
out=Path(__file__).resolve().parents[2]/'artifacts/action_query/natural'
metrics={}
for mode in ('old','new'):
 m=metrics[mode]={}
 runs=[np.load(out/f'test{s}.npz') for s in (11,23,37)]
 p=np.mean([r[mode] for r in runs],0)
 err=abs(p-runs[0]['y'])
 a=p[384:].reshape(8,2,12,4)
 m['original']=err[1:384:2].mean(0).tolist()
 m['natural']=err[384:].mean(0).tolist()
 m['view_gap']=abs(a[:,0]-a[:,1]).mean((0,1)).tolist()
 m['held_squat']=float(a[:,:,7,1].mean())
 m['step_hip']=float(a[:,:,2:6:2,0].mean())
 for key in ('red','portrait','korean','real','black','full1','full2'):
  d=out if mode=='new' else out.parent/'v3'
  a=np.loadtxt(d/f'{key}_new.csv',delimiter=',',skiprows=1)
  t,p=a[:,0],a[:,1:]
  def mean(l,h):return p[(t>=l)&(t<h)].mean(0).round(4).tolist()
  scores=m[key]=dict(mean=mean(0,1000),rate=(p>=.25).mean(0).round(4).tolist())
  if key in ['red','portrait']:
   scores.update(hold=mean(26,34),frame=mean(28.9,29.1),step=mean(23.7,25.4),standing=mean(15,22))
  if key=='korean':scores.update(front=mean(0,11),back=mean(20,33))
  if key=='real':scores.update(twist=mean(12.9,13.1))
for k in metrics['old']:
 print(k,metrics['old'][k],metrics['new'][k])
(out/'report.json').write_text(json.dumps(metrics,indent=2))
