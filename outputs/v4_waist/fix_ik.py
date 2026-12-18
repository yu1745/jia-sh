from score_waist import *
sys.path.insert(0,str(H.parent/'temporal_v5/expand'))
import pose_data as pd
from native_gl import Renderer
import cv2 as cv
sys.path.insert(0,str(H.parent/'scale10k'))
from prepare import pack,v
from functools import lru_cache
files={r['id']:R/r['file'] for r in json.load(open(R/'data/manifests/motions.json',encoding='utf8'))}
@lru_cache(maxsize=12)
def corrected(k,wear):
 tr,end,_=v.read(files[k].read_bytes())
 a=pack(tr,end+1)
 o=pd.avatar(wear).orig
 for side,key,col in [('左','LFoot',53),('右','RFoot',80)]:
  bind=o[key]/[.105,.105,-.105]
  pos,rot=v.world_foot_ik(lambda name:v.sample(tr.get(name),end+1),side,bind)
  a[:,col:col+3]=pos;a[:,col+3:col+7]=rot
 return a
def fixed(c):
 a=corrected(c['id'],c['wear'])[c['start']:c['start']+240].copy()
 assert a.shape==(240,87)
 for col in (10,53,80):a[:,col:col+3]-=np.array(c['delta'])/.105
 return a
def positions(c,a):
 rig=pd.avatar(c['wear'])
 a,drift=pd.align_targets(rig,a)
 mat=rig.matrices(a)
 _,qc=pd.ground(rig,mat,a)
 j=np.einsum('ji,tjik->tjk',rig.loc,mat[:,rig.pick,:,:3])
 return j,drift,qc
from clean import support_distance as audit
if __name__=='__main__':
 cs=json.loads((H/'kpop_plan.json').read_text())
 ren=Renderer()
 stats=[];pics=[];demo=[13,18,20,25,26]
 for i,c in enumerate(cs):
  old=motion(c);a=fixed(c)
  assert np.allclose(old[:,:53],a[:,:53],atol=.0002)
  u,du,_=positions(c,old);j,dj,qc=positions(c,a)
  before=audit(u);after=audit(j)
  t=int(np.argmax(gf(before,5)))
  rgb=ren.render(c,data=a)
  np.save(P/f'fixed{i}.npy',rgb)
  metrics=[i,c['id'],round(float(before.max()),3),round(float(after.max()),3),int((before>.35).sum()),int((after>.35).sum()),round(float(dj.max()),3),pd.checks(j,c)['flags']]
  print(metrics)
  stats.append(metrics)
  if i in demo:
   orig=np.load(P/f'krgb{i}.npy',mmap_mode='r')
   pic=np.hstack([orig[t],rgb[t],rgb[max(t-12,0)],rgb[min(t+12,239)]])
   cv.putText(pic,str(i),(6,34),0,1,(255,0,0),2)
   pics.append(cv.resize(pic,(560,240)))
 cv.imwrite(str(H/'ik.jpg'),np.vstack(pics)[:,:,::-1])
 (H/'ik.json').write_text(json.dumps(stats))
