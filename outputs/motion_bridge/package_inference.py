"""Private inference package with the exact frozen backbone, tail and control head."""
from pathlib import Path
import zipfile,hashlib,json
H=Path(__file__).resolve().parent
R=H.parents[1]
J=R/'outputs/jepa'
S=R/'outputs/semantic_proto'
files=[R/'checkpoint'/f for f in ('requirements.txt','reproduce.py')]
files+=[p for p in (J/'upstream').rglob('*') if p.is_file() and (p.suffix=='.py' or p.name=='LICENSE')]
files+=[J/'features.py',J/'probe_train.py',J/'hi/best.pt',R/'work/jepa/model.safetensors']
files+=[S/f for f in ('semantic_net.py','seeds_v2.json','best.pt','inference.py')]
files+=[H/'arm_head.py',H/'infer_video.py',H/'pca.pt']
files+=[H/f'arms_pca_paired_{seed}.pt' for seed in [125,515,918]]
target=R/'archives/semantic-v2-inference.zip'
entries={}
with zipfile.ZipFile(target,'x',allowZip64=True) as z:
    for f in sorted(files)+[H/'INFERENCE.md']:
        name=f.relative_to(R).as_posix() if f.suffix!='.md' else 'README.md'
        with f.open('rb') as s:entries[name]=hashlib.file_digest(s,'sha256').hexdigest()
        z.write(f,name)
    z.writestr('SHA256.json',json.dumps(entries,indent=2))
print('packaged',len(entries),target.stat().st_size)
