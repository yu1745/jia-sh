"""Audit Git's index, the motion library, legacy paths and versioned checkpoints."""
from pathlib import Path
import argparse, csv, hashlib, json, subprocess
from vmd_library import ROOT, MAP, INDEX
from snapshot import digest
from sources import SOURCE, allowed

def ensure(ok,info):
    if not ok:raise RuntimeError(info)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)
def check(deep=False,local=False):
    index={}
    for record in git('ls-files','-s','-z').split(b'\0'):
        if not record:continue
        info,p=record.split(b'\t',1)
        index[p.decode()]=info.split()[1].decode()
    assets=json.loads((ROOT/'data/v5/sha256.json').read_text())
    for name,sha in assets.items():
        path='data/v5/'+name
        ensure(Path(name).name==name and path in index and digest(ROOT/path)==sha,path)
    for path in index:
        if path.startswith('data/v5/') and path[8:] in assets:continue
        if path=='outputs/semantic_proto/best.pt':continue
        ensure(not path.startswith(('work/','artifacts/','cache/','data/local/','archives/')) and
               '/node_modules/' not in path and Path(path).suffix.lower() not in
               {'.raw','.bin','.npy','.npz','.mp4','.pt','.pth','.safetensors','.onnx','.pyc','.glb','.ckpt','.mkv','.webm'},path)
    with INDEX.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    names={r['path'] for r in rows}
    ensure(len(rows)==len(names) and names=={p for p in index if p.lower().endswith('.vmd')},'Git and VMD index differ')
    ensure(names=={p.relative_to(ROOT).as_posix() for p in (ROOT/'data/vmd').rglob('*.vmd')},'Unindexed VMD')
    for row in rows:
        path=row['path'];f=ROOT/path
        ensure(f.stat().st_size==int(row['bytes']),path)
        if deep:
            content=f.read_bytes()
            ensure(content.startswith(b'Vocaloid Motion Data') and hashlib.sha256(content).hexdigest()==row['sha256'],path)
            h=hashlib.new({40:'sha1',64:'sha256'}[len(index[path])])
            h.update(f'blob {len(content)}\0'.encode());h.update(content)
            ensure(h.hexdigest()==index[path],f'Git contents differ: {path}')
        if local:
            parent=f.parent.relative_to(ROOT/'data/vmd').as_posix()
            legacy=ROOT/MAP[parent]/f.name
            ensure(legacy.samefile(f) or digest(legacy)==row['sha256'],legacy)
    motions=json.loads((INDEX.parent/'motions.json').read_text(encoding='utf8'))
    id_map={r['motion_id']:r['path'] for r in rows if r['motion_id']}
    ensure(len(motions)==len(id_map) and all(id_map[str(m['id'])]==m['file'] for m in motions),'Motion IDs')
    for p in SOURCE.rglob('*'):
        if p.is_file() and allowed(p):
            ensure(p.relative_to(ROOT).as_posix() in index,p)
            if local:
                dst=ROOT/'work'/p.relative_to(SOURCE)
                ensure(dst.samefile(p) or digest(dst)==digest(p),dst)
    count=0;versions=0
    for p in sorted((ROOT/'versions').glob('*.json')):
        model=json.loads(p.read_text(encoding='utf8'))
        ensure(model['entry'] in index,model['entry'])
        if local:
            git('cat-file','-e',model['branch']+':'+model['entry'])
            for item in model['weights']:
                f=ROOT/item['archive']
                ensure(f.stat().st_size==item['bytes'] and digest(f)==item['sha256'],f)
                count+=1
        versions+=1
    print('OK',len(index),'tracked files,',len(rows),'VMD,',len(motions),'training IDs,',versions,'versions,',count,'local weights verified')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--deep',action='store_true');a.add_argument('--local',action='store_true')
    args=a.parse_args()
    check(args.deep,args.local)
