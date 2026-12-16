from precalc import *
from views import views
torch.set_num_threads(2)
for i in range(160):
 s=shard('diverse',i)
 while not s.with_suffix('.json').exists():time.sleep(5)
 precalc('diverse',i+1)
 dst=P/'packed'/f'diverse{i:03}.view.npy'
 np.save(dst,np.stack([views(c) for c in manifest(s)]).astype('f'))
