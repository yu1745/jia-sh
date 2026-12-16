from pathlib import Path
w=Path('work/mining_round2')
p=Path('outputs/training/mining/round2')
s=(p.parent/'scan.py').read_text(encoding='utf-8-sig')
s=s[:s.index('P=pathlib')]+"""import json
P=pathlib.Path('outputs/training/mining/round2')
R=pathlib.Path.cwd()
W=R/'work/mining_round2'
rows=[dict(repo='pool',git_blob=f.stem,path='pool/'+f.name,flags=0,file=f) for f in (R/'work/vmdpool').glob('*.vmd')]
rows.extend(dict(repo='existing',git_blob=f.stem,path=f.name,flags=0,file=f) for f in (R/'outputs/samples').glob('*.vmd'))
nold=len(rows)
for task in sorted(W.glob('tasks*.json')):
 for t in json.loads(task.read_bytes()):
  f=W/'review'/(t['sha']+'.vmd')
  if f.exists():rows.append(dict(t,git_blob=t['sha'],flags=0,file=f))
"""+s[s.index('dtype='):s.index('with ThreadPoolExecutor')].replace("f=(R/'outputs/samples'/r['path']) if old else (W/(r['git_blob']+'.vmd'))","f=r.pop('file')").replace("title=r['path'].split('/')[1] if not old else r['path']","title=r['path']")
(p/'check.py').write_text(s,encoding='utf8')
