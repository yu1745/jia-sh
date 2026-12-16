from eval15 import *
from multiview_eval import tokens,video
from visual_depth import infer
from temporal_ref import correct
o=HERE.parent
d=np.load(o/'holdout15.npz')
z=d['points'];box=d['box']
v=tokens(video(o/'holdout15.mp4',d['crops'])[:,:,:,::-1].copy())
x=-infer(z,box,v)
y,q,idx=correct(z,box,x,d['scores'])
t=-target(15,np.arange(5100,5280),0)[0][:,2]
assert np.max(abs(y+d['xyz'][:,2]))<.0001
print('before after zero span',abs(t-x).mean(),abs(t-y).mean(),abs(t).mean(),np.ptp(t),np.ptp(y))
np.savetxt(HERE/'ref15_5100_0.csv',np.c_[np.arange(5100,5280),t,x,y,q,np.isin(np.arange(180),idx)],delimiter=',',header='frame,vmd_x,frozen_x,reference_x,quality,anchor',comments='')
rise=np.loadtxt(HERE/'ref11_5400_0.csv',delimiter=',',skiprows=1)
assert np.max(abs(rise[:,3]+np.load(o/'anchor_rise.npz')['xyz'][:,2]))<.0001
print('rise verified')
