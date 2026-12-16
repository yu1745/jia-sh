from pathlib import Path
import os,json,sys,csv,subprocess,concurrent.futures as cf
os.environ['OPENBLAS_NUM_THREADS']='1'
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'sixh';D=P/'motion';D.mkdir(exist_ok=True)
sys.path.insert(0,str(H.parent/'scale10k'))
from prepare import pack,v,np
def process(r):
 f=D/(str(r['id'])+'.raw')
 if f.exists():return
 t,end,_=v.read(Path(r['file']).read_bytes())
 a=pack(t,end+1)
 assert np.isfinite(a).all() and a.shape[1]==87
 a.tofile(f.with_suffix('.tmp'));f.with_suffix('.tmp').replace(f)
if __name__=='__main__':
 path=H/'sources.json'
 rows=json.loads(path.read_text()) if path.exists() else []
 seen={r['git_blob'] for r in rows}
 candidates=list(csv.DictReader((H.parent/'training/mining/inventory/candidates.csv').open(encoding='utf-8-sig')))
 for r in csv.DictReader((H.parent/'training/mining/round3/candidates.csv').open(encoding='utf-8-sig')):
  candidates.append(dict(r,kind='collected',split='unassigned'))
 for r in candidates:
  if r['git_blob'] in seen or r['kind']!='collected' or r['split'] in ['dev','test'] or int(r['windows'])<4:continue
  if r['repo'] in ('motions7','motions10','motions11'):continue
  if len(rows)>=510 and r['repo'] in ('motions14','motions15'):continue
  seen.add(r['git_blob'])
  r.update(id=10000+len(rows),role={'motions14':'dev','motions15':'test'}.get(r['repo'],'train'))
  rows.append(r)
 path.write_text(json.dumps(rows,indent=1))
 print('sources',len(rows),flush=True)
 with cf.ProcessPoolExecutor(4) as pool:
  for i,_ in enumerate(pool.map(process,sorted(rows,key=lambda x:x['role']=='train'))):
   if i%50==0:print('pack',i,flush=True)
 js=(W/'scale10k/rig.cjs').read_text().replace('scale10k','sixh/motion').replace("f=>f.endsWith('.raw')","f=>f.endsWith('.raw')&&Number(f.split('.')[0])%6===Number(process.argv[2])")
 (P/'rig.cjs').write_text(js)
 procs=[subprocess.Popen(['node','sixh/rig.cjs',str(i)]) for i in range(6)]
 assert all(p.wait()==0 for p in procs)
 print('done',len(rows))

