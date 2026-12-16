"""Run this file alongside the ZIP archives and SHA256SUMS.txt. Python 3.11+, no third-party imports."""
from pathlib import Path
import zipfile,argparse,hashlib,shutil
def extract(src,dest,mode):
    checks={k:h for h,k in (r.split() for r in (src/'SHA256SUMS.txt').read_text(encoding='ascii').splitlines() if r)}
    names=['semantic-v2-inference.zip'] if mode=='inference' else ['semantic-v2-full.zip']
    if mode=='research':names+=['motion-bridge-data.zip','motion-bridge-source.zip']
    size=0
    for name in names:
        print('Checking',name,flush=True)
        with open(src/name,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=checks[name]:raise ValueError(name)
        with zipfile.ZipFile(src/name) as z:
            for info in z.infolist():
                f=(dest/info.filename).resolve()
                if not f.is_relative_to(dest):raise ValueError(info.filename)
                size+=info.file_size
    dest.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(dest).free<size+200_000_000:raise OSError('Insufficient free space')
    for name in names:
        print('Restoring',name,flush=True)
        with zipfile.ZipFile(src/name) as z:z.extractall(dest)
    print('Restored',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('inference','frozen','research'))
    p.add_argument('target',type=Path)
    p.add_argument('--archives',type=Path,default=Path(__file__).parent)
    args=p.parse_args()
    if args.target.exists():p.error('Choose a new target directory')
    extract(args.archives.resolve(),args.target.resolve(),args.mode)
