from pathlib import Path
import numpy as np,json
P=Path(__file__).parent/'restart/paired'
d={}
for k in ['augment','pre','pre_var','late','late_var']:
 v=np.mean([np.load((P if k=='augment' else P/'features')/f'{k}_{i}.npz')['test'] for i in [11,23,37]],axis=0).reshape(3,53,240).astype(float)
 e=v-v.mean(0)
 b=e.mean(2,keepdims=True)
 d[k]=dict(total_rms=float(np.mean(e**2)**.5),offset_rms=float(np.mean(b**2)**.5),dynamic_rms=float(np.mean((e-b)**2)**.5),bias_share=float(np.mean(b**2)/np.mean(e**2)))
 print(k,*[round(x,5) for x in d[k].values()])
(P/'features/offsets.json').write_text(json.dumps(d,indent=2))
