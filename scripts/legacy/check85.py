import numpy as np
from pathlib import Path
o=Path('outputs')
a=np.loadtxt(o/'real85.csv',delimiter=',',skiprows=1)
b=np.loadtxt(o/'real85_anchors.csv',delimiter=',',skiprows=1)
c=np.loadtxt(o/'real85_normalized.csv',delimiter=',',skiprows=1)
assert a.shape==(2550,11) and np.isfinite(a).all() and np.isfinite(c).all()
assert np.abs(c[:,2:8]).max()<=1 and np.all(c[[0,-1],5:8]==0)
assert np.allclose(c[:,8:11],a[:,5:8])
print('anchor count, quality, detection, hip',b[:,2].sum(),b[:,1].mean(),np.sum(a[:,8]>0),a[:,9].mean())
print('ranges',np.percentile(a[:,2:8],[0,50,100],axis=0).round(2))
for k in range(2,8):
 v=abs(np.diff(a[:,k])); print(k,'peak delta',v.max().round(3),'at',round(v.argmax()/30,2))
r=np.load(o/'real85.npz')['R']
x,y,z=np.deg2rad(a[:,5:8]).T
p=np.stack((r[:,2,2],-r[:,0,2],-r[:,1,2]),axis=1)
pred=np.stack((np.cos(y)*np.cos(z),np.cos(y)*np.sin(z),-np.sin(y)),axis=1)
print('X axis consistency',abs(p-pred).max())
assert abs(p-pred).max()<.001
