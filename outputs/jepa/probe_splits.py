from probe_eval import *
def split_scores():
 rows=[];wins=[];case=[]
 inc=np.array([[i for i in range(195) if i%65==j] for j in range(65)])
 small=np.ptp(gt[:65,:,2],axis=1)<.30
 true_turn=np.array([len(t)>0 for t in ev[:65]])
 masks={'orig':np.arange(65),'02':np.arange(65,130),'04':np.arange(130,195),'new':np.arange(65,195),'small':inc[small].ravel(),'large':inc[~small].ravel(),'turn':inc[true_turn].ravel(),'no_turn':inc[~true_turn].ravel()}
 for n in names:
  avg={}
  for k in parts:
   tags=[U/f'{n}_{k}_{s}_eval.npz' for s in seeds]
   if not all(p.exists() for p in tags):continue
   stats=[dict(np.load(p)) for p in tags]
   def at(ix):
    a=[compute(dict(count=len(ix),**{key:v[ix].sum() for key,v in mat.items()})) for mat in stats]
    return {key:np.mean([x[key] for x in a]) for key in a[0]}
   for label,ix in masks.items():
    rows.append(dict(model=n,layer=k,split=label,videos=len(ix),**at(ix)))
   avg[k]=[at(ix) for ix in inc]
   for j,id in enumerate(ids):
    case.append(dict(model=n,layer=k,id=id,**{key:avg[k][j][key] for key in ['yaw','over90','depth_mm','amplitude_mm','step_mm']},events=len(ev[j]),mean_matches=np.mean([v['tp'][inc[j]].mean() for v in stats])))
  for k in avg:
   if k=='token' or 'token' not in avg:continue
   for key in ('yaw','depth_mm','step_mm','amplitude_mm'):
    dif=np.array([b[key]-a[key] for a,b in zip(avg['token'],avg[k])])
    wins.append(dict(model=n,vs_token=k,metric=key,lower=int((dif<0).sum()),median=np.median(dif),mean=dif.mean(),worst_id=ids[dif.argmax()],best_id=ids[dif.argmin()]))
 save('splits.csv',rows);save('wins.csv',wins);save('case.csv',case)
if __name__=='__main__':split_scores()
