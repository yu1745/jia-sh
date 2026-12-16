import urllib.request,json,concurrent.futures as cf,urllib.parse,pathlib
p=pathlib.Path('work/mining_round2')
u=['https://api.github.com/users/Carlutic/repos?per_page=100&page='+str(i) for i in [2,3,4,5]]
u+=['https://api.github.com/search/repositories?per_page=100&q='+urllib.parse.quote(q) for q in ['MMD size:>100000 language:JavaScript','MMD dance size:>20000','MMD motions in:readme size:>500000','MMD size:>100000 language:TypeScript','MMD size:>100000 language:HTML','MMD VMD size:>50000 in:readme']]
def run(a):
 i,url=a
 try:
  b=urllib.request.urlopen(url,timeout=18).read();d=json.loads(b);(p/f'list{i+20}.json').write_bytes(b)
  if i<=3:print('carlutic',[(x['name'],x['size']) for x in d if 'motion' in x['name']])
  else:print(i,[x['full_name'] for x in d.get('items',[])][:26])
 except Exception as e: print(i,e)
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(run,enumerate(u)))
