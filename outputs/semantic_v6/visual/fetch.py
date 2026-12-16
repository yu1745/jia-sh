"""Download the pinned large encoder. Verify the SHA before replacing the local file."""
from pathlib import Path
import requests,hashlib,time
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
ROOT=PROJECT/'cache/runs/c40_visual/indoor01'
ROOT.mkdir(exist_ok=True,parents=True)
MODEL='mnmly/vjepa2.1-vit-large-384'
REV='2594eca8e13354b2ac4e8ed806561e4d6d8a98e8'
SHA='3f0ae79eeed94cb8bc6c62040cdc09243461a919fa30890f1cc7412669c7f656'
FILE=ROOT.parent/'vit_large.safetensors'
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download():
    if FILE.exists() and digest(FILE)==SHA:return
    tmp=FILE.with_suffix('.partial')
    for host in ['modelscope.cn','huggingface.co','hf-mirror.com','huggingface.co']:
        if host=='modelscope.cn':
            meta=requests.get(f'https://{host}/api/v1/models/{MODEL}',timeout=12)
            if meta.status_code==404:continue
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            with requests.get(f'https://{host}/{MODEL}/resolve/{REV}/model.safetensors',
                 stream=True,headers={'Range':f'bytes={offset}-'} if offset else {},timeout=45) as r:
                print(host,r.status_code,flush=True)
                r.raise_for_status()
                if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {offset}-')
                with open(tmp,'ab' if r.status_code==206 else 'wb') as f:
                    for i,x in enumerate(r.iter_content(2**20)):
                        f.write(x)
                        if i%64==0:print(f.tell(),flush=True)
            if digest(tmp)!=SHA:
                tmp.unlink()
                raise ValueError('checksum')
            tmp.replace(FILE)
            print('verified',SHA,flush=True)
            return
        except Exception as e:print(host,type(e).__name__,flush=True)
    raise RuntimeError('No verified encoder')
if __name__=='__main__':download()
