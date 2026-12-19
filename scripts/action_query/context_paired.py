from pathlib import Path
import numpy as np,json
folder=Path(__file__).resolve().parents[2]/'artifacts/action_query/context8'
def load(key):
 with np.load(folder/f'{key}.npz') as a:return a['p'].mean(0),a['y'],a['period']
p,y,period=load('short')
result={}
for key in ['dense','local','global2','global4']:
 if not (folder/f'{key}.npz').exists():continue
 q,z,rate=load(key)
 assert np.array_equal(z,y) and np.array_equal(rate,period)
 delta=abs(q-y)-abs(p-y)
 d=delta[:,:,[0,1,3]].mean((1,2))
 ids=np.random.default_rng(202612).integers(0,len(d),(10000,len(d)))
 ci=np.percentile(d[ids].mean(1),[2.5,97.5])
 result[key]=dict(mean=float(d.mean()),interval=ci.tolist(),wins=int((d<0).sum()))
 print(key,'MAE difference',round(float(d.mean()),4),'CI',ci.round(4),'wins',int((d<0).sum()))
for k in ['short',*result]:
 pred=load(k)[0]
 mask=period>=48
 print(k,'slow n',mask.sum(0),'fast MAE',np.round([abs(pred[~mask[:,j],:,j]-y[~mask[:,j],:,j]).mean() for j in range(4)],4))
(folder/'paired.json').write_text(json.dumps(result,indent=2))
