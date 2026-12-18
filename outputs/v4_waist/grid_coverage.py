from score_waist import *
from native_gl import camera
q=np.loadtxt(H/'quarantine.csv',delimiter=',')
ok=(q[:,2]==0)&(q[:,3]<10)
ix=np.r_[np.flatnonzero(ok[1238:])+1238,np.flatnonzero(ok[1196:1238])+1196,np.flatnonzero(ok[:1196])]
dest=H/'vit_probe/space'
def project(i):
 c=recipes[i];key=c['wear']
 if key not in rigs:rigs[key]=Rig(W/'rocket'/(key+'.glb'))
 r=rigs[key]
 idx={r.names[j]:i for i,j in enumerate(r.joints)}
 keys=[s+part for part in ('Thigh','UpperArm','Calf','Foot') for s in 'LR']
 loc=np.array([np.r_[r.orig[k],1.] for k in keys])
 mat=r.matrices(motion(c))
 j=np.einsum('ji,tjik->tjk',loc,mat[:,[idx[k] for k in keys],:,:3])
 vp=np.frombuffer(camera(c)[1],dtype='f').reshape(4,4)
 h=j@vp[:3]+vp[3]
 return h[:,:,:2]/h[:,:,3:]*[108,-192]+[112,192]
uv=np.array([project(i) for i in ix])
np.save(dest/'uv.npy',uv)
def inside(z):return ((z>=[64,128])&(z<[192,256])).all(-1)
y=abs(lab['labels'][ix,:,13])
for sub in [slice(159),slice(193,None)]:
 for th in [0,.35,.65]:
  z=uv[sub][y[sub]>=th]
  print(sub,th,len(z),np.round([inside(z[:,:2].mean(1)).mean()]+[inside(z[:,i:i+2]).all(1).mean() for i in range(0,8,2)],4),flush=True)
