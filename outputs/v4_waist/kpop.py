from score_waist import *
sys.path.insert(0,str(H.parent/'temporal_v5/expand'))
import pose_data as pd
from native_gl import Renderer
import cv2 as cv
sel={10008:'FEARLESS',10160:'Thumbs Up',10168:'Ditto',10261:'Give It To Me',10268:'The Feels',10310:'Tail'}
assert not set(sel)&set(lab['ids'])
plan=json.loads((pd.LOG/'plan.json').read_text())
rows=[];ys=[];cs=[]
for idx,c in enumerate(plan):
 if c['id'] not in sel or c['variant']!=0 or 'bottom' in c:continue
 assert c['id'] in pd.allowed
 c=dict(c,wear=['01','03','05','07','08','09'][idx%6],bgseed=recipes[idx%1196]['bgseed'])
 j,sl,qc=pd.poses(c)
 # Keep only clips with stable contact.
 if qc[0]>.24 or qc[1]>.075:continue
 if pd.checks(j[sl],c)['flags']:continue
 y=pd.labels(j,sl,c['theta'])
 z,_=score(-1,(c,j[sl]))
 ys.append(np.c_[y,z,np.ones_like(z)])
 rows.append([idx,c['id'],c['start']]);cs.append(c)
print(len(rows),pd.Counter(v[1] for v in rows))
rng=np.random.default_rng(411)
zz=np.array(ys)[:,:,40:44]
print('strong',(zz>=.35).sum((0,1)))
chosen=[]
for k in range(4):
 pool=np.flatnonzero((abs(zz[:,:,k])>=.35).sum(1)>=5)
 for i in rng.permutation(pool):
  if i not in chosen:chosen.append(int(i));break
for key in sel:
 options=[i for i,r in enumerate(rows) if r[1]==key]
 if options and not set(options)&set(chosen):chosen.append(int(rng.choice(options)))
ren=Renderer(indoor=True)
pics=[];report=[]
for i in chosen:
 c=cs[i].copy()
 c['bgseed']=recipes[0]['bgseed']
 a=motion(c);rgb=ren.render(c,data=a)
 peak=abs(zz[i,:,len(pics)]) if len(pics)<4 else abs(zz[i]).max(1);t=int(rng.choice(np.flatnonzero(peak>=.35))) if peak.max()>=.35 else int(peak.argmax())
 A=Rotation.from_quat(a[t,13:17]*[-1,-1,1,1]).as_matrix()
 c.update(theta=float(np.arctan2(-A[2,0],A[0,0])+np.pi/2),distance=2.8,aim=.95,height=.95,offset=0.,fov=44.)
 shift=a[:,10:13].copy();shift[:,1]=0
 for u in (10,53,80):a[:,u:u+3]-=shift
 side=ren.render(c,data=a)
 pics.append(np.hstack([rgb[t],side[max(0,t-8)],side[t],side[min(239,t+8)]]))
 report.append([i,sel[c['id']],t,zz[i,t].round(2).tolist()])
print(report)
(H/'kpop_review.json').write_text(json.dumps(report,indent=2))
cv.imwrite(str(H/'kpop.jpg'),cv.resize(np.vstack(pics),(464,len(pics)*199))[:,:,::-1])
(H/'kpop_plan.json').write_text(json.dumps(cs))
np.savez(P/'kpop.npz',y=np.array(ys,'f'),rows=rows)
