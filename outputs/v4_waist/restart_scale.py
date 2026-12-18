from restart_labels import *
sys.path[:0]=[str(H.parent/'factorial_v5'),str(H.parent/'temporal_v5/native')]
from dataset import recipes
from native_gl import camera
def compute(i):
 c=recipes[i].copy()
 with np.load(W/f"semantic_v4/rig/{lab['source_rows'][i]}.npz") as r:
  j=r['j'][int(r['offset']):][:240].astype(float)
 v=np.frombuffer(camera(c)[1],dtype='f').reshape(4,4)
 w=j@v[:3]+v[3]
 z=w[:,:,:2]/w[:,:,3:]
 angle=np.deg2rad(c['fov']/2)
 # Single fixed zoom. No tracking. Include room for extremities.
 span=(np.abs(z)+np.array([.08*384/216,.13])/np.maximum(w[:,:,3:],.1)/np.tan(angle)).max()
 mult=float(np.clip(.98/span,1,1.8))
 c['fov']=float(2*np.rad2deg(np.arctan(np.tan(angle)/mult)))
 return mult,c
if __name__=='__main__':
 zoom=np.array([compute(i)[0] for i in ix])
 for sl in [slice(193,None),slice(0,159)]:
  print(np.percentile(zoom[sl],[0,10,25,50,75,90,100]),np.mean(zoom[sl]>1.1))
