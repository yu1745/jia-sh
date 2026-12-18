from dual_cache import *
e=reproduce.core()
for i in [*range(24),*range(32,40)]:
 cacheone(e,np.load(store/f's{i}.npy'),f's{i}')
 print(i,flush=True)
