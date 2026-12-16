"""Local-only VMD sources. Canonical files in data/vmd, old working paths are NTFS hard links."""
import argparse,csv,hashlib,json,os
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'data/manifests/vmd.csv'
MAP={'catalog':'work/catalog2','initial':'work/vmdpool','review/round2':'work/mining_round2/review',
     'review/round3':'work/mining_round3/review','examples':'outputs/samples','generated':'outputs/recombine'}
def link(src,dst):
    if dst.exists():
        if not dst.samefile(src):
            if dst.read_bytes()!=src.read_bytes():raise ValueError(f'Conflicting file: {dst}')
        return
    dst.parent.mkdir(exist_ok=True,parents=True)
    os.link(src,dst)
def restore():
    for bucket,path in MAP.items():
        for f in (ROOT/'data/vmd'/bucket).glob('*.vmd'):link(f,ROOT/path/f.name)
def ingest():
    raw=json.loads((ROOT/'outputs/sixh/sources.json').read_text(encoding='utf8'))
    byname={Path(x['file']):x for x in raw}
    records=[]
    for bucket,path in MAP.items():
        for src in sorted((ROOT/path).glob('*.vmd')):
            dst=ROOT/'data/vmd'/bucket/src.name
            link(src,dst)
            content=dst.read_bytes()
            row=byname.get(src,{})
            sha=hashlib.sha256(content).hexdigest()
            records.append(dict(path=dst.relative_to(ROOT).as_posix(),sha256=sha,bytes=len(content),
                vmd_header=int(content.startswith(b'Vocaloid Motion Data')),motion_id=row.get('id',''),
                usage=row.get('usage','unclassified'),source_repo=row.get('repo',''),source_blob=row.get('git_blob','')))
        print(bucket,len(records),flush=True)
    assert len(records)>0
    assert len({str(x['id']) for x in raw}-{str(x['motion_id']) for x in records})==0
    assert sum(bool(r['motion_id']) for r in records)==len(raw)
    INDEX.parent.mkdir(exist_ok=True,parents=True)
    with INDEX.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    INDEX.with_suffix('.tmp').replace(INDEX)
    print('vmd',len(records),'unique',len(set(r['sha256'] for r in records)),Counter(r['vmd_header'] for r in records))
def check(deep=False):
    with INDEX.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    assert {r['path'] for r in rows}=={p.relative_to(ROOT).as_posix() for p in (ROOT/'data/vmd').rglob('*.vmd')}
    for r in rows:
        f=ROOT/r['path'];assert f.stat().st_size==int(r['bytes']),f
        if deep:assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256'],f
    print('OK',len(rows),'VMD sources')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('task',choices=['ingest','restore','check','checksum'])
    cmd=a.parse_args().task
    if cmd=='ingest':ingest()
    elif cmd=='restore':restore()
    else:check(cmd=='checksum')

