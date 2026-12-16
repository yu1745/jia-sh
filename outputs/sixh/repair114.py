import packed as p
import numpy as np
i=114
a=np.load(p.P/'train/s114.npy')
with p.cf.ThreadPoolExecutor(4) as pool:blocks=list(pool.map(p.pack,a))
dst=p.C/'train114.lz4'
tmp=dst.with_suffix('.repair')
with tmp.open('wb') as f:
 np.cumsum([808]+list(map(len,blocks)),dtype='<i8').tofile(f);f.writelines(blocks)
tmp.replace(dst)
out=np.empty_like(a[0])
for j,block in enumerate(p.read('train',114)):
 p.decode(block,out)
 assert np.array_equal(a[j],out)
print('verified all 100 clips')
