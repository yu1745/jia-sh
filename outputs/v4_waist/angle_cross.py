"""Compare two never-seen bodies under the SAME fitted probe, all 28 holdout pairs."""
from angle_probe import *
from itertools import combinations
def run():
 x=np.empty((12,8,3,12,9,768),'f')
 for i,b in enumerate(bodies):
  for j,v in enumerate(views):
   for k,a in enumerate(amps):
    with np.load(C/f'{b}_{v}_{a}.npz') as raw:x[:,i,j,:,k]=raw['z'][...,:768]
 rows=[]
 for n,data in enumerate(x.reshape(12,len(T),768)):
  values=[]
  for i,j in combinations(range(8),2):
   te=(B==i)|(B==j);tr=~te
   mu=data[tr].mean(0,dtype=float);sd=data[tr].std(0,dtype=float).clip(1e-7)
   a=(data[tr]-mu)/sd
   gram=a.T@a;gram.flat[::len(gram)+1]+=.1*len(a)
   beta=solve(gram,a.T@(T[tr]-20),assume_a='pos',check_finite=False)
   p=(20+((data[te]-mu)/sd)@beta).reshape(2,36,9)
   def correct(t):return np.mean((t>0)+.5*(t==0))
   values.append([correct(np.diff(p,axis=2)),correct(p[:,:,1:]-p[::-1,:,:-1]),correct(p[:,:,2:]-p[::-1,:,:-2]),abs(p[0]-p[1]).mean(),abs(p-amps).mean()])
  r=np.mean(values,0)
  rows.append([n+1,*r]);print(n+1,r.round(3),flush=True)
 np.savetxt(D/'cross.csv',rows,delimiter=',',header='layer,same5,cross5,cross10,same_angle_gap_deg,mae',comments='')
if __name__=='__main__':
 with threadpool_limits(limits=3):run()
