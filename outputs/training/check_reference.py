from eval15 import *
from temporal_ref import correct
evaluate(True)
rows=[]
for f,path in [(5400,W/'visnew'),(2450,W/'fresh11'),(1720,HERE.parent/'rtm_video'),(4800,W/'blind_old'),(5940,W/'deep11'),(4500,W/'check11'),(2160,W/'final11')]:
 a=np.load(path.with_suffix('.npz'));x=np.loadtxt(HERE/f'visual_{f}.csv',skiprows=1,delimiter=',')
 y,q,idx=correct(a['points'],a['box'],x[:,4],a['scores'])
 row=[f,len(idx),abs(x[:,1]-x[:,4]).mean(),abs(x[:,1]-y).mean(),np.ptp(x[:,1]),np.ptp(y)]
 rows.append(row);print(np.round(row,3))
 if f==5400:np.savetxt(HERE/'ref11_5400_0.csv',np.c_[x[:,0:2],x[:,4],y,q,np.isin(np.arange(180),idx)],delimiter=',',header='frame,vmd_x,frozen_x,reference_x,quality,anchor',comments='')
np.savetxt(HERE/'reference_previous.csv',rows,delimiter=',',header='frame,n_anchors,frozen_mae,reference_mae,true_span,pred_span',comments='')
