"""Download and verify the Zenodo archive, resuming verified ranges only."""
from pathlib import Path
import requests,hashlib,time,concurrent.futures,shutil
root=Path(__file__).resolve().parents[2]/'work/motion_bridge'
tmp=root/'ranges'
tmp.mkdir(exist_ok=True,parents=True)
url='https://zenodo.org/api/records/7821844/files/EmokineDataset_v1.0.zip/content'
size=1673070017
block=16*1024*1024
def part(i):
    f=tmp/f'{i:05}.part'
    start=i*block
    end=min(size,start+block)-1
    if f.exists() and f.stat().st_size==end-start+1:return f
    for attempt in range(8):
        try:
            r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(12,50))
            assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}' and len(r.content)==end-start+1,r.status_code
            f.write_bytes(r.content)
            return f
        except Exception as e:
            print(i,attempt,str(e)[:80],flush=True);time.sleep(min(60,3*2**attempt))
    raise RuntimeError(i)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    with open(root/'transfer.zip','wb') as out:
        for i,p in enumerate(pool.map(part,range((size+block-1)//block))):
            with p.open('rb') as src:shutil.copyfileobj(src,out)
            if i%10==0:print(i,flush=True)
with open(root/'transfer.zip','rb') as a:assert hashlib.file_digest(a,'md5').hexdigest()=='58a42e6a2fc8687fc095761cc648c53b'
(root/'transfer.zip').replace(root/'verified.zip')
print('verified')
