"""Preserve local generator sources and portable experiment inputs, never array caches."""
import argparse, csv, json, os, re
from pathlib import Path
from vmd_library import ROOT, INDEX, link, restore as restore_vmd

SOURCE=ROOT/'scripts/legacy'
MAN=INDEX.parent
PLANS={'v4_jobs':'work/semantic_proto/jobs.json','pure':'outputs/pure/plan.json',
       'axes32':'outputs/axes32/extra.json','distill':'outputs/distill/full.json'}
EXT={'.py','.js','.cjs','.mjs','.tpl','.ts','.ps1','.jsx','.css','.sh'}
def allowed(p):
    return p.suffix in EXT or p.name in {'package.json','package-lock.json','template.html','original.html','compare.html','variants.html'}
def audit(p):
    if re.search(rb'(?i)SESSDATA|Bearer [\w.-]{15}|hf_[a-zA-Z0-9]{20}|ghp_|api_key\s*=|access_token\s*=|password\s*=',p.read_bytes()):
        raise RuntimeError(f'Review credentials before staging {p}')
def export():
    work=ROOT/'work'
    scripts=[p for glob in ('*','*/*') for p in work.glob(glob)
             if allowed(p) and p.is_file() and p.relative_to(work).parts[0] not in {'ort12','node_modules'}]
    for p in scripts:
        audit(p)
        link(p,SOURCE/p.relative_to(work))
    print(len(scripts),'generator sources')
    for key,path in PLANS.items():
        src=ROOT/path
        audit(src)
        (MAN/(key+'.json')).write_bytes(src.read_bytes())
    db=json.loads((ROOT/'outputs/sixh/sources.json').read_text(encoding='utf8'))
    with INDEX.open(encoding='utf8') as stream:
        paths={row['motion_id']:row['path'] for row in csv.DictReader(stream) if row['motion_id']}
    assert len(paths)==len(db)
    for row in db:
        path=paths[str(row['id'])]
        assert (ROOT/path).samefile(row['file'])
        row['file']=path
    (MAN/'motions.json').write_text(json.dumps(db,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    audit(MAN/'motions.json')
def restore():
    restore_vmd()
    for p in SOURCE.rglob('*'):
        if p.is_file() and allowed(p):link(p,ROOT/'work'/p.relative_to(SOURCE))
    for sub in ('cache/render','cache/runs'):
        if (ROOT/sub).is_dir():link(SOURCE/'stressgarment.js',ROOT/sub/'stressgarment.js')
    for key,path in PLANS.items():
        dst=ROOT/path
        raw=(MAN/(key+'.json')).read_bytes()
        if dst.exists():
            if raw!=dst.read_bytes():raise ValueError(f'Local plan differs: {dst}')
        else:
            dst.parent.mkdir(exist_ok=True,parents=True)
            dst.write_bytes(raw)
    from vmd_library import MAP
    data=json.loads((MAN/'motions.json').read_text(encoding='utf8'))
    for row in data:
        path=Path(row['file']).relative_to('data/vmd')
        row['file']=str(ROOT/MAP[path.parent.as_posix()]/path.name)
    dst=ROOT/'outputs/sixh/sources.json'
    if dst.exists():
        if json.loads(dst.read_text(encoding='utf8'))!=data:raise ValueError(f'Local manifest differs: {dst}')
    else:
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
    print('Restored legacy links, plans and',len(data),'training paths')
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('action',choices=['export','restore'])
    (export if args.parse_args().action=='export' else restore)()
