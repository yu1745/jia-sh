from action_cache_paths import action_cache
from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parents[2]
folder=root/'artifacts/action_query/context8'
store=action_cache('context8')
rows={}
for k in ['short','dense','local','global2','global4']:
 path=folder/f'{k}.npz'
 if not path.exists():continue
 with np.load(path) as a:
  preds,y,period=a['p'],a['y'],a['period']
 p=preds.mean(0)
 error=abs(p-y)
 row=rows[k]=dict(mae=error.mean((0,1)).tolist(),mean=float(error.mean()),seed_mae=abs(preds-y).mean((1,2,3)).tolist())
 for speed,mask in [('slow',period>=48),('fast',period<=30)]:
  active=(y>=.4)&mask[:,None,:]
  row[speed]=dict(mae=[float(error[:,:,j][mask[:,j]].mean()) for j in range(4)],recall=((p>=.35)&active).sum((0,1))/active.sum((0,1)))
  row[speed]['recall']=row[speed]['recall'].tolist()
 row['inactive']=((p>=.35)&(y<.05)).sum((0,1))/(y<.05).sum((0,1))
 row['inactive']=row['inactive'].tolist()
 row['primary']=float(error[:,:,[0,1,3]].mean())
 row['slow_primary_recall']=float(np.mean(np.array(row['slow']['recall'])[[0,1,3]]))
 row['primary_fpr']=float(np.mean(np.array(row['inactive'])[[0,1,3]]))
 runs=[np.load(store/(f'four{i}.npz' if k=='global4' else f'{i}.npz')) for i in range(72)]
 src='short' if k=='dense' else k
 row['ms']=float(np.median([r[src+'_ms'] for r in runs]))
 row['peak_mib']=float(np.max([r[src+'_mem'] for r in runs]))
 for r in runs:r.close()
 print(k,round(row['ms']),round(row['mean'],4),np.round(row['mae'],3),'slow',np.round(row['slow']['mae'],3),'recall',np.round(row['slow']['recall'],2),'fp',np.round(row['inactive'],2))
(folder/'summary.json').write_text(json.dumps(rows,indent=2))
