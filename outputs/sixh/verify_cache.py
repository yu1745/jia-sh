import packed as p
import numpy as np,hashlib,json
def verify(part,i):
 raw=p.P/part/f's{i:03}.npy'
 assert raw.is_file() and (raw.with_suffix('.json')).exists()
 blocks=p.read(part,i)
 a=np.load(raw)
 assert a.shape==(100,25,192,112,12) and a.dtype==np.uint8
 out=np.empty_like(a[0])
 for j,b in enumerate(blocks):
  p.decode(b,out)
  if not np.array_equal(a[j],out):raise RuntimeError('pixel mismatch')
 return dict(role=part,shard=i,size=raw.stat().st_size,packed_size=(p.C/f'{part}{i:03}.lz4').stat().st_size,verified=len(blocks))
rows=[]
for part,n in [('train',140),('extra',9)]:
 for i in range(n):
  rows.append(verify(part,i))
  if i%10==0:print(part,i,flush=True)
(p.H/'pixel_check.json').write_text(json.dumps(rows,indent=1))
print('verified',sum(r['verified'] for r in rows),flush=True)
