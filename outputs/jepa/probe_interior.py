from probe_eval import *
def split():
 rows=[]
 target=yaw(gt)
 ok=np.hypot(gt[...,5],gt[...,11])>=.25
 for n in names:
  for k in parts+['deployed']:
   files=[L/f'{n}_{k}_{s}.npz' for s in seeds]
   if k=='deployed':
    pred=[np.concatenate([old[n+str(i)] for i in range(3)])]
   elif all(p.exists() for p in files):
    pred=[angles(np.load(p)['pred'][-195:]) for p in files]
   else:continue
   e=np.stack([abs((yaw(p)-target+180)%360-180) for p in pred])
   for start,end in [(0,30),(30,240),(60,240)]:
    mask=ok.copy();mask[:,:start]=False;mask[:,end:]=False
    v=e[:,mask]
    rows.append(dict(model=n,layer=k,from_s=start/30,to_s=end/30,yaw=v.mean(),over90=100*(v>90).mean()))
 save('interior.csv',rows)
if __name__=='__main__':split()
