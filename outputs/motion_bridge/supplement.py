"""Local add-on to semantic-v2-full.zip. Only recognizable research inputs and run outputs."""
from pathlib import Path
import hashlib,json,zipfile,sys,subprocess
H=Path(__file__).resolve().parent
R=H.parents[1]
A=R/'archives'
W=R/'work'
P=W/'motion_bridge'
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def inputs():
    for role in ('train','dev','test'):
        for suffix in ('','_ids'):yield W/f'lexicon/{role}{suffix}.npy'
    for k in ('outputs/real90.npz','outputs/real85.npz','work/rtm.onnx','work/dino_new.npz','work/leginputs.npz'):
        yield R/k
    for p in (P/'verified.zip',P/'emokine.npz',P/'arm_targets.npz',P/'rgb.npy',P/'rgb_pca.npy',P/'paired_rgb.npz',P/'paired_rgb_pca.npz'):
        yield p
    for name in ('first','second','occlusion','wide'):
        for prefix in ('','pca_'):yield P/f'{prefix}hold_{name}.npz'
    for p in sorted(P.glob('probe_*.npy')):yield p
    for p in sorted(H.glob('*.pt')):yield p
    for p in sorted((H/'assets/videos').glob('*-30fps.mp4')):yield p
def pack():
    files=list(inputs())
    assert len(set(files))==len(files) and all(f.is_file() for f in files)
    out=A/'motion-bridge-data.zip'
    with zipfile.ZipFile(out,'x',allowZip64=True) as z:
        records=[]
        for f in files:
            k=f.relative_to(R).as_posix()
            records.append(dict(path=k,bytes=f.stat().st_size,sha256=sha(f)))
            z.write(f,k)
        z.writestr('research-assets.json',json.dumps(records,indent=2))
    print(len(files),out.stat().st_size,sha(out))
def check():
    entries=json.loads((R/'research-assets.json').read_text())
    for r in entries:
        f=R/r['path']
        if not f.is_file() or f.stat().st_size!=r['bytes'] or sha(f)!=r['sha256']:raise ValueError(r['path'])
    print('verified',len(entries))
if __name__=='__main__':
    if sys.argv[1:]==['--create']:pack()
    elif sys.argv[1:]==['--check']:check()
    else: raise SystemExit('Specify --create in the research workspace or --check in the extracted copy')
