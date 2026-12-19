from pathlib import Path
import numpy as np,csv
dest=Path(__file__).resolve().parents[2]/'artifacts/action_query/temporal'
with (dest/'metrics.csv').open('w',newline='') as stream:
 w=csv.writer(stream)
 w.writerow(['model','mode','positive_mean','negative_mean','recall_at_035','fpr_at_035','hip_mae','squat_mae','arm_mae','bend_mae'])
 for k in ['original','base','loss','delta','match']:
  with np.load(dest/f'{k}.npz') as data:p,y=data['p'],data['y']
  for j,name in enumerate(['normal','still','shuffle','sparse','reverse']):
   a=p[j].reshape(-1,12,4)
   pos=a[:,1:6:2,0];neg=a[:,0:6:2,0]
   stats=[pos.mean(),neg.mean(),(pos>=.35).mean(),(neg>=.35).mean(),*abs(p[j]-y[j]).mean(0)]
   if j in [1,2]:stats[2:4]=[np.nan,np.nan]
   if j==2:stats[4:]=[np.nan]*4
   w.writerow([k,name,*stats])
   if j in [0,3]:print(k,name,np.round(stats,3))
