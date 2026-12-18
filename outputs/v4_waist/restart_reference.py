"""Reference heads. Identical readout, matching sample order, seeds and optimizer."""
import grid_probe as gp
from restart_labels import *
import time,torch
assert np.array_equal(ix,gp.ix)
meta=np.load(D/'labels.npz')
def reference(mode):
 gp.raw=(gp.root/'cache/v4_waist/grid336_original') if mode=='A' else (C/'B20')
 a=gp.prep(336,len(ix))
 for key in (['strength'] if mode=='A' else ['old','strength']):
  gp.dest=D/f'{mode}_{key}';gp.dest.mkdir(exist_ok=True)
  gp.y=meta[key].astype('f')
  for seed in [11,23,37]:
   if (gp.dest/f'336_{seed}.json').exists():continue
   print('start',mode,key,seed,flush=True)
   gp.train(a,336,seed)
if __name__=='__main__':reference(sys.argv[1])
