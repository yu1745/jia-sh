import urllib.request,json,concurrent.futures as cf,urllib.parse,hashlib,sys
from pathlib import Path
w=Path('work/mining_round2');p=w/'review';p.mkdir(exist_ok=True)
tasks=[]
for repo in sys.argv[1:] or ['jakcm/mmd-agent-motion','trungpq163/MikuMikuDanceE_v932x64','blackspotbear/MMDViewer','Ch3225/MikuMikuXR']:
 d=json.loads((w/(repo.replace('/','_')+'.tree.json')).read_bytes())
 for i in d['tree']:
  f=i['path'];name=f.split('/')[-1]
  if not f.lower().endswith('.vmd') or i['size']<150000 or name=='idle.vmd':continue
  if repo.startswith('trung') and (f.startswith('UserFile/Effect') or any(k in f and name!=v for k,v in [('Horizon','HORIZON モーション.vmd'),('Scream','scream1.vmd'),('Unknown Mother-Goose','Unknown.vmd'),('牵丝戏','motion6430.vmd')])):continue
  if repo.startswith('Ch') and i['size']<10000000:continue
  if any(k in f for k in ('stages/','wagu/','walk.vmd','run.vmd','/model/','walk_n_run/','/kl/','/12/Haku','/12/Luka','/12/Teto','/12/Rin','/Pico/LEFT','/Pico/RIGHT','SpringShowerR.vmd','_R.vmd','Koneko2.vmd')):continue
  if i['sha'] in [a['sha'] for a in tasks] or Path('work/vmdpool',i['sha']+'.vmd').exists():continue
  url='https://raw.githubusercontent.com/'+repo+'/'+d['sha']+'/'+urllib.parse.quote(f)
  tasks.append(dict(repo=repo,path=f,url=url,size=i['size'],sha=i['sha']))
def download(t):
 try:
  file=p/(t['sha']+'.vmd')
  if not file.exists():
   b=urllib.request.urlopen(t['url'],timeout=70).read()
   assert b.startswith(b'Vocaloid Motion Data') and hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()==t['sha']
   file.write_bytes(b)
  print('ok',t['path'][-55:],flush=True)
 except Exception as e: print(t['path'][-45:],e,flush=True)
(w/('tasks'+(sys.argv[1].split('/')[0] if len(sys.argv)>1 else '')+'.json')).write_text(json.dumps(tasks,ensure_ascii=False),encoding='utf8')
with cf.ThreadPoolExecutor(5) as pool:list(pool.map(download,sorted(tasks,key=lambda x:x['size'])))
