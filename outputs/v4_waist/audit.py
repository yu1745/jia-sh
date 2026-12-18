from score_waist import *
sys.path.insert(0,str(H.parent))
import vmd6 as v
from collections import Counter
import csv
v.NAMES+=('左足IK','右足IK','左足IK親','右足IK親')
files={r['id']:R/r['file'] for r in json.load(open(R/'data/manifests/motions.json',encoding='utf8'))}
def transform(k):
 tr,end,_=v.read(files[k].read_bytes())
 a=np.memmap(W/f'sixh/motion/{k}.raw','f','r').reshape(-1,87)
 t,q=v.sample(tr.get('全ての親'),len(a))
 fixed=a.copy()
 for side,j in [('左',53),('右',80)]:
  p,r=v.sample(tr.get(side+'足IK'),len(a))
  assert np.allclose(p,a[:,j:j+3],atol=.001)
  fixed[:,j:j+3]=t+v.rotate(q,p)
  fixed[:,j+3:j+7]=v.mul(q,r)
 return a,fixed,bool(np.max(np.abs(q[:,:3]))>1e-4),any(side+'足IK親' in tr for side in '左右')
def distance(a):
 return np.linalg.norm(((a[:,53:56]+a[:,80:83])*.5-a[:,10:13])[:,[0,2]],axis=1)*.105
if __name__=='__main__':
 res=[]
 for k in sorted(set(lab['ids'])):
  if k not in files:continue
  try:a,b,rot,parent=transform(k)
  except Exception as e: print('error',k,repr(e),flush=True);continue
  for i in np.flatnonzero(lab['ids']==k):
   start=recipes[i]['start'];sl=slice(start,start+240)
   u=distance(a[sl]);v1=distance(b[sl])
   diff=np.linalg.norm(a[sl,53:56]-b[sl,53:56],axis=1)*.105
   res.append([i,k,rot,parent,np.median(diff),np.median(u),np.median(v1),int((u>.45).sum()),int((v1>.45).sum())])
 with open(H/'audit.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('row,id,rotation,ikparent,shift,old,new,bad_old,bad_new'.split(','));w.writerows(res)
 for s in (range(N),range(N,D),range(D,len(lab['ids']))):
  z=np.array([r for r in res if r[0] in s])
  print(len(z),(z[:,4]>.05).sum(),(z[:,4]>.2).sum(),(z[:,5:7]>.45).sum(0),z[:,7:].sum(0),z[:,2:4].sum(0))
