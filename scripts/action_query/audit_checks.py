"""Regression checks for the candidate scorer, without altering training labels."""
from audit_scores import g,score,reference,block,dest,np
def run():
 for body in ('01','02','03','04','05','07','08','09'):
  m=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))
  batches=[]
  for cm in [1.5,5.8,15.3,24.8,39.8]:
   a=m.copy();a[:,11]=-cm/10.5;batches.append(a)
  a=np.concatenate(batches)
  w,f=score(body,a)
  assert np.all(np.diff(w[:,1])>=-1e-6) and w[0,1]<.01 and w[-1,1]>.95
  assert abs(f[1,0,8]-40)<.1
  for k in (10,53,80):a[:,k:k+3]+=[1.,2.,-1.]
  moved,_=score(body,a)
  assert np.allclose(moved,w,atol=.0001)
 for i in range(56):
  c,a,y=block(i)
  w,f=score(c['wear'],a)
  assert w[7,1]>.5 and w[7,1]>w[6,1]+.4
  assert max(w[:6:2,0])<.001
 z=np.load(dest/'labels.npz')
 assert z['frames'].shape==(4512,20,11)
 assert z['candidate'].shape==(4512,4)
 print('OK')
if __name__=='__main__':run()
