import urllib.request,json,concurrent.futures as cf,urllib.parse,pathlib,sys
p=pathlib.Path('work/mining_round2')
def run(name):
 try:
  path=p/(name.replace('/','_')+'.tree.json')
  if not path.exists():
   b=urllib.request.urlopen('https://api.github.com/repos/'+name+'/git/trees/HEAD?recursive=1',timeout=15).read()
   path.write_bytes(b)
  d=json.loads(path.read_bytes());v=[x for x in d['tree'] if x['path'].lower().endswith('.vmd')]
  vp=[x for x in v if x['size']>130000];print(name,len(v),len(vp),sum(x['size'] for x in vp)//10**6,[x['path'] for x in vp[:2]],flush=True)
 except Exception as e: print(name,e)
with cf.ThreadPoolExecutor(5) as pool:list(pool.map(run,sys.argv[1:]))
