from audit_infer import *
import inspect
cases=[(10366,0),(10366,1),(10366,2),(10437,0),(10448,1),(10503,2),(10265,2),(10196,0),(10303,1)]
def clips():
 import high
 scope=vars(high).copy()
 source=inspect.getsource(high.render).replace("seed=9800000+i","seed=c['audit_seed']")
 exec(source,scope)
 jobs=groups()
 picks=[next((n,c) for n,c in enumerate(jobs) if 42+65*j<=n<107+65*j and c['id']==id) for id,j in cases]
 def save(i,x):
  n,c=picks[i];np.save(P/f'fail_{n}.npy',x);print(n,c['id'],flush=True)
 print(scope['render']([dict(c,audit_seed=9800000+n) for n,c in picks],save))
if __name__=='__main__':clips()
