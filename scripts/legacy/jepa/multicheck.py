import torch,numpy as np,sys,json
from train_stride import *
torch.set_num_threads(3)
a=arrays(range(42),1,False)
dev=np.load(W/'axes32/rgb.npz');y=torch.from_numpy(dev['y'][dev['dev']])
for k in (1,3,6):
 a=arrays(range(42),k,False)
 print('stride',k)
 m=Readout('mean').eval()
 with torch.no_grad():
  scores=[]
  for x,g in zip(a.split(4),y.split(4)):
   with torch.autocast('cpu',dtype=torch.bfloat16):
    v=x[...,0,:].reshape(len(x),60,84,96)
    z=m.a(v)
    p,r=m.decoder(z)
   scores.append(metrics((z,p,r),g[:,:,:3],g[:,:,3:].unflatten(-1,(3,3)),z))
  print(torch.cat(scores).mean(0))