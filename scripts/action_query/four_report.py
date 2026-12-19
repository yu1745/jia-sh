import json
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'artifacts/action_query/v3'
report={}
for k in ('old','new'):
 p=np.mean([np.load(out/f'test{s}.npz')[k] for s in (11,23,37)],0)
 y=np.load(out/'test11.npz')['y']
 section=report[k]={}
 section['original_mae']=abs(p[1:384:2]-y[1:384:2]).mean(0).tolist()
 for name,j in [('native',384),('wide',480)]:
  a=p[j:j+96].reshape(8,12,4)
  def stats(v):return [float(v.mean()),float((v>=.25).mean())]
  section[name]=dict(step=stats(a[:,0:6:2,0]),twist=stats(a[:,1:6:2,0]),hold=stats(a[:,7,1]),no_squat=stats(a[:,6:12:2,1]))
 for name in ['red','portrait','full1','full2','black','real','korean']:
  a=np.loadtxt(out/f'{name}_{k}.csv',delimiter=',',skiprows=1)
  t=a[:,0]
  def segment(lo,hi):return a[(t>=lo)&(t<hi),1:].mean(0).round(4).tolist()
  d=section[name]=dict(mean=segment(0,1000),rate=(a[:,1:]>=.25).mean(0).round(4).tolist())
  if name in ('red','portrait'):
   d.update(step_turn=segment(23.7,25.4),low=segment(26,34),frame=segment(28.9,29.1),standing=segment(15,22))
  if name=='korean':d.update(front=segment(0,11),back=segment(20,33))
  if name=='real':d.update(twist13=segment(12.9,13.1))
(out/'report.json').write_text(json.dumps(report,indent=2))
for key in report['old']:
 print(key)
 for k in ('old','new'):print(k,report[k][key])
