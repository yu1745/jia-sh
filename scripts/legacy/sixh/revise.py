from pathlib import Path
p=Path('outputs/sixh/common.py')
s=p.read_text()
s=s.replace('class Reader(base.Reader):', '''import packed
from concurrent.futures import ThreadPoolExecutor
class Reader(base.Reader):
 def __init__(self):
  super().__init__()
  self.decoders=ThreadPoolExecutor(4)
  self.cache={}
  self.bytes=0''')
s=s.replace("self.parts[num]=np.load(s.with_suffix('.npy'),mmap_mode='r')",'''if num not in self.cache:
     blocks=packed.read(*num)
     self.cache[num]=blocks
     self.bytes+=sum(b.nbytes for b in blocks)
     while self.bytes>41*1024**3:
      discard=self.cache.pop(next(iter(self.cache)))
      self.bytes-=sum(b.nbytes for b in discard)
    self.parts[num]=self.cache[num]''')
s=s.replace('refs=[]','refs=[];work=[]').replace('np.copyto(out[i],self.parts[num][j%100])','work.append(self.decoders.submit(packed.decode,self.parts[num][j%100],out[i]))').replace('  return self.buffers[k]', '  for job in work:job.result()\n  return self.buffers[k]')
s=s.replace("  x=torch.from_numpy(np.load(s.with_suffix('.npy'),mmap_mode='c'))","""  x=torch.from_numpy(np.load(s.with_suffix('.npy')))
  excluded=set(json.loads((H/'exclude.json').read_text())[part])
  ix=[k for k,r in enumerate(cs) if r['id'] not in excluded]
  x,j,c,u=[a[ix] for a in (x,j,c,u)]
  cs=[cs[k] for k in ix]""")
p.write_text(s)
