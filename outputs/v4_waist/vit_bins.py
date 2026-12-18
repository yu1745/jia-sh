import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score
p=Path(__file__).resolve().parent/'vit_probe'
h=np.load(p/'strength_gt.npy')
def report(v):
 g=h>=.35
 r=lambda x,y:float(np.corrcoef(x.ravel(),y.ravel())[0,1])
 print('r, strong r, MAE, strong MAE, recall, precision, AP, within strong windows')
 print(np.round([r(h,v),r(h[g],v[g]),abs(h-v).mean(),abs(h[g]-v[g]).mean(),(v[g]>=.35).mean(),g[v>=.35].mean() if (v>=.35).any() else 0,average_precision_score(g.ravel(),v.ravel()),np.mean([r(a,b) for a,b in zip(h,v) if (a>=.35).sum()>=20])],4))
 for lo,hi in zip([0,.1,.2,.35,.5,.65],[.1,.2,.35,.5,.65,2]):
  mask=(h>=lo)&(h<hi)
  if mask.any():print(lo,mask.sum(),mask[:53].any(1).sum(),np.round([h[mask].mean(),v[mask].mean(),abs(h[mask]-v[mask]).mean()],4))
 m=g.sum(1)>=20
 print('peaks',h[m].max(1).mean(),v[m].max(1).mean(),v[m][np.arange(m.sum()),h[m].argmax(1)].mean())
for i in [11,23,37]:report(np.load(p/f'strength_{i}_False.npy'))
print('ensemble')
report(np.mean([np.load(p/f'strength_{i}_False.npy') for i in [11,23,37]],0))
print('negative')
report(np.load(p/'strength_11_True.npy'))
