from common import *
def precalc(part,n):
 for i in range(n):
  f=P/'packed'/f'{part}{i:03}.pt'
  if f.exists():continue
  s=shard(part,i)
  while not s.with_suffix('.json').exists():time.sleep(5)
  a=base.labels(manifest(s))
  temp=f.with_suffix('.labels.tmp')
  torch.save(a,temp);os.replace(temp,f)
  if i%10==0:print(part,i,flush=True)
if __name__=='__main__':
 torch.set_num_threads(2)
 for key in sys.argv[1:]:
  name,count=key.split('=')
  precalc(name,int(count))

