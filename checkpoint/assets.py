"""Private local snapshot only. Separate cold data from the Git history."""
import hashlib, json, shutil, sys, os, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
C=ROOT/'checkpoint'
folder=ROOT/'archives/semantic-v2'
def sha(f):
    with open(f,'rb') as s:
        h=hashlib.sha256()
        while data:=s.read(4<<20): h.update(data)
        return h.hexdigest()
def items():
    explicit=['work/semantic_proto/jobs.json','work/semantic_proto/labels.npz',
        'work/jepa/model.safetensors','outputs/jepa/hi/best.pt','outputs/jepa/probe/k6_space_grid_203.pt',
        'work/jepa/fail_81.npy','work/dino_new30.mp4','work/jepa/followup/targets.npy',
        'work/rocket/01.glb','work/rocket/LICENSE.md','work/node_modules/three/build/three.cjs',
        'work/node_modules/three/LICENSE','work/node_modules/three/package.json']
    for p in explicit: yield ROOT/p,p
    for p in (ROOT/'outputs').glob('BV*.mp4'):
        if p.stem in ('BV1FyHX6zEUN_0330-0500','BV1FyHX6zEUN_0735-0900','BV1rRhGekE4N','BV1axJ969EpA'):
            yield p,p.relative_to(ROOT).as_posix()
    for p in (ROOT/'outputs/semantic_proto').rglob('*'):
        if p.is_file() and p.suffix in ('.npz','.mp4','.png','.jpg','.csv'):
            yield p,p.relative_to(ROOT).as_posix()
    jobs=json.loads((ROOT/'work/semantic_proto/jobs.json').read_text())
    sources={x['id']:Path(x['file']) for x in json.loads((ROOT/'outputs/sixh/sources.json').read_text())}
    for k in sorted({c['id'] for c in jobs}|{10802,10418}):
        f=sources[k]
        if f.suffix.lower()!='.vmd' or not f.resolve().is_relative_to(ROOT/'work'):raise ValueError(k)
        yield f,f'work/original_vmd/{k}.vmd'
        for ext in ('bin','raw'):
            p=f'work/sixh/motion/{k}.{ext}'
            yield ROOT/p,p
    for c in jobs[1806:1871]:
        k=c['id']
        for p in (f'work/distill/full/{k}.npy',f'work/pure/held/{k}_02.npy',f'work/pure/held/{k}_04.npy'):
            yield ROOT/p,p
    for i in range(2001):
        p=f'work/jepa/probe/vj{i}.npy'
        yield ROOT/p,p

def copy_assets():
    jobs=list(items())
    assert len({k for f,k in jobs})==len(jobs)
    print(len(jobs),'files',sum(f.stat().st_size for f,k in jobs),'bytes',flush=True)
    if folder.exists():raise FileExistsError('Refusing to overwrite an existing backup')
    folder.mkdir(parents=True)
    def copy(pair):
        f,k=pair
        d=folder/k
        d.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,d)
        h=sha(f)
        if sha(d)!=h:raise IOError(k)
        return dict(path=k,bytes=f.stat().st_size,sha256=h)
    result=[]
    with ThreadPoolExecutor(4) as pool:
        for i,r in enumerate(pool.map(copy,jobs)):
            result.append(r)
            if (i+1)%500==0:print('copied and verified',i+1,flush=True)
    (C/'assets.json').write_text(json.dumps(sorted(result,key=lambda r:r['path']),indent=1)+'\n')
    print('done',len(result))
def check():
    entries=json.loads((C/'assets.json').read_text())
    def verify(r):
        p=ROOT/r['path']
        if not p.is_file() or p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:
            return r['path']
    with ThreadPoolExecutor(4) as pool:
        errors=list(filter(None,pool.map(verify,entries)))
    if errors:raise SystemExit('Missing or changed: '+str(errors[:15]))
    print('verified',len(entries),sum(x['bytes'] for x in entries),'bytes')
if __name__=='__main__':
    if sys.argv[1:]==['--create']:copy_assets()
    elif sys.argv[1:]==['--check']:check()
    else: raise SystemExit('Choose --check (from extracted archive) or --create (original local workspace only)')
