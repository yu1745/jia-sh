from pathlib import Path
import numpy as np,json,sys
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;P=H.parents[1]/'work/sixh'
sys.path.insert(0,str(H.parent))
from vmd6 import mul,mix
def angles(r):
 return np.rad2deg(np.unwrap(np.stack([np.arctan2(r[:,1,0],r[:,1,1]),np.arcsin(r[:,1,2].clip(-1,1)),-np.arctan2(r[:,0,2],r[:,2,2])],1),axis=0))
def truth(c):
 a=np.memmap(P/'motion'/f"{c['id']}.raw",'f',mode='r').reshape(-1,87)[c['start']:c['start']+100].astype(float)
 q=mix(a[:,13:17],mul(a[:,17:21],a[:,21:25]),.6)
 cam=Rotation.from_euler('y',c['theta']).as_matrix()
 r=cam@Rotation.from_quat(q).as_matrix()
 pos=(a[:,10:13]-a[0,10:13])@cam.T*.105
 return pos,r
exc=json.loads((H/'exclude.json').read_text())['test']
rows=[(i,k,c) for i in range(4) for k,c in enumerate(json.loads((P/'test'/f's{i:03}.json').read_text())['jobs']) if c['id'] not in exc]
metrics=np.load(H/'test_new_single.npz')
assert np.array_equal(metrics['ids'],[c['id'] for _,_,c in rows])
m=metrics['metrics']
ref=[truth(c) for _,_,c in rows]
yaw=np.array([np.ptp(angles(r)[:,2]) for p,r in ref])
depth=np.array([np.ptp(p[:,2]) for p,r in ref])
if __name__=='__main__':
 for key,order in [('median',np.argsort(abs(m[:,1]-np.median(m[:,1])))),('turn',np.argsort(-yaw)),('depth',np.argsort(-depth)),('error',np.argsort(-m[:,1]))]:
  print(key)
  for j in order[:6]:
   c=rows[j][2];print(j,c['id'],c['start'],np.round([yaw[j],depth[j],m[j,1],m[j,4],m[j,8]],2))
