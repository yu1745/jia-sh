"""Visual comparison only. The real videos have no angle annotations."""
from real_clips import KEYS as keys,real_grid
from scale_fit import torch,np,old,cache,out,sys,pool,json
from scale_eval import ensemble
from unified_real import decode,encode,encoder
from concurrent.futures import ThreadPoolExecutor

@torch.inference_mode()
def extract():
 pending=[k for k in keys if not real_grid(k).exists()]
 if not pending:return
 e=encoder()
 with ThreadPoolExecutor(1) as executor:
  future=executor.submit(decode,pending[0])
  for i,key in enumerate(pending):
   rgb=future.result()
   if i+1<len(pending):future=executor.submit(decode,pending[i+1])
   n=len(rgb);starts=np.unique(np.r_[np.arange(0,n-239,120),n-240])
   x=torch.cat([pool(encode(e,rgb[t:t+240])).cpu() for t in starts])
   del rgb
   grid=real_grid(key)
   grid.parent.mkdir(exist_ok=True,parents=True)
   tmp=grid.with_suffix('.partial.npz')
   np.savez(tmp,x=x.numpy(),starts=starts,n=n)
   tmp.replace(grid)
   print('features',key,x.shape,flush=True)

def merge(p,starts,n):
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 total=np.zeros(n);den=np.zeros(n)
 for t,z in zip(starts,p):
  total[t:t+240]+=w*z;den[t:t+240]+=w
 assert den.min()>0
 return total/den

def compare(adapt=False):
 name='real_mix' if adapt else 'real'
 tags='AEF' if adapt else 'ABCD'
 d=out/name;d.mkdir(exist_ok=True)
 summary={}
 for k in keys:
  with np.load(real_grid(k)) as data:
   x=torch.from_numpy(data['x']).cuda()
   series=[merge(ensemble(tag,x).mean(0),data['starts'],int(data['n'])) for tag in tags]
  prev=np.loadtxt(old/'grid'/f'{k}.csv',skiprows=1,delimiter=',')[:,1]
  assert np.mean(abs(prev-series[0]))<.1
  stats={}
  for tag,p in zip(tags,series):
   stats[tag]=dict(std=float(p.std()),p95=float(np.percentile(abs(p),95)),avg_diff=float(np.mean(abs(p-prev))))
  summary[k]=stats
  np.savetxt(d/f'{k}.csv',np.column_stack([np.arange(len(prev))/30,*series]),delimiter=',',header='seconds,'+','.join(tags),comments='',fmt='%.5f')
  print(k,stats[tags[-1]],flush=True)
 (out/(name+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
 torch.set_num_threads(3)
 if '--compare' in sys.argv:compare('--adapt' in sys.argv)
 else:extract()
