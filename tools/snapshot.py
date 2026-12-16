"""Save a model version with immutable local weights and a tracked checksum manifest."""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
from vmd_library import ROOT

def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def snapshot(name,branch,files,entry):
    if not name or Path(name).name!=name or name in ('.','..'):
        raise ValueError('Pass a single version name')
    subprocess.run(['git','check-ref-format','--branch',branch],check=True,cwd=ROOT)
    dest=ROOT/'versions'/f'{name}.json'
    if dest.exists():raise FileExistsError(dest)
    rows=[]
    for path in files:
        p=(ROOT/path).resolve(strict=True)
        rel=p.relative_to(ROOT).as_posix()
        if p.suffix not in ('.pt','.safetensors','.pth'):raise ValueError(rel)
        sha=digest(p)
        archive=ROOT/f'artifacts/checkpoints/{name}'/rel
        archive.resolve().relative_to(ROOT/'artifacts/checkpoints')
        archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.exists():
            with archive.open('xb') as f,p.open('rb') as src:shutil.copyfileobj(src,f)
        if digest(archive)!=sha:raise ValueError(f'Archive conflict: {archive}')
        rows.append(dict(file=rel,sha256=sha,bytes=p.stat().st_size,archive=archive.relative_to(ROOT).as_posix()))
    if not (ROOT/entry).is_file():raise FileNotFoundError(entry)
    dest.parent.mkdir(exist_ok=True)
    with dest.open('x',encoding='utf8') as f:
        json.dump(dict(version=name,branch=branch,entry=entry,weights=rows),f,indent=2)
        f.write('\n')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('version');a.add_argument('branch');a.add_argument('entry');a.add_argument('weights',nargs='+')
    args=a.parse_args()
    snapshot(args.version,args.branch,args.weights,args.entry)
