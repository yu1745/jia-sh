from common import *
def views(rec):
 j,u=target(rec)
 p=np.arctan2(rec['aim']-rec['height'],rec['distance'])
 k=j[:,[5,6,11,12]].mean(1)
 z=k[:,2]*np.cos(p)+k[:,1]*np.sin(p)
 f=np.tan(np.deg2rad(rec['fov']/2))*2
 assert np.min(z)>0
 return np.stack([np.log(z*f/2.5),np.log(z/3.6),np.full(100,np.log(f/.68))],1)
if __name__=='__main__':
 for part,n in [('old',100),('train',140),('extra',120),('travel',160)]:
  for i in range(n):
   dst=P/'packed'/f'{part}{i:03}.view.npy'
   if not dst.exists():
    a=np.stack([views(c) for c in manifest(shard(part,i))]).astype('f')
    np.save(dst,a)
   if i%20==0:print(part,i,flush=True)
