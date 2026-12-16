import ctypes as ct,numpy as np,sys,json,time,concurrent.futures as cf,os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'sixh';C=P/'packed';C.mkdir(exist_ok=True)
lib=ct.CDLL(str(Path(sys.executable).parents[2]/'Library/bin/lz4.dll'))
compress=lib.LZ4_compress_default
decompress=lib.LZ4_decompress_safe
compress.argtypes=decompress.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
def decode(a,out):
 n=decompress(a.ctypes.data,out.ctypes.data,a.nbytes,out.nbytes)
 if n!=out.nbytes:raise RuntimeError('bad compressed block')
 np.bitwise_xor(out[1:],out[0],out=out[1:])
def pack(a):
 x=a.copy()
 np.bitwise_xor(x[1:],x[0],out=x[1:])
 b=np.empty(x.nbytes+65536,'u1')
 n=compress(x.ctypes.data,b.ctypes.data,x.nbytes,b.nbytes)
 assert n>0
 decode(b[:n],x)
 assert np.array_equal(a,x)
 return b[:n].tobytes()
def read(part,i):
 f=C/f'{part}{i:03}.lz4'
 data=np.fromfile(f,'u1')
 offsets=data[:808].view('<i8')
 assert offsets[0]==808 and offsets[-1]==len(data)
 return [data[a:b] for a,b in zip(offsets,offsets[1:])]
def build(part,n):
 src=W/'scale10k' if part=='old' else P/part
 with cf.ThreadPoolExecutor(4) as pool:
  for i in range(n):
   dst=C/f'{part}{i:03}.lz4'
   if dst.exists():continue
   while not (src/f's{i:03}.json').exists():time.sleep(5)
   if shutil.disk_usage(P).free<20*1024**3:raise RuntimeError('disk reserve')
   start=time.perf_counter()
   a=np.load(src/f's{i:03}.npy')
   blocks=list(pool.map(pack,a))
   offsets=np.cumsum([808]+list(map(len,blocks)),dtype='<i8')
   with dst.with_suffix('.tmp').open('wb') as f:
    offsets.tofile(f);f.writelines(blocks)
   dst.with_suffix('.tmp').replace(dst)
   print(time.strftime('%H:%M:%S'),part,i,round(offsets[-1]/a.nbytes,3),round(time.perf_counter()-start,2),flush=True)
   del a,blocks
if __name__=='__main__':
 for arg in sys.argv[1:]:
  part,n=arg.split('=');build(part,int(n))
