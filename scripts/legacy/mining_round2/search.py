import urllib.request,json,concurrent.futures as cf,urllib.parse,pathlib
p=pathlib.Path('work/mining_round2')
u=['https://api.github.com/users/Carlutic/repos?per_page=100','https://huggingface.co/api/datasets/NghiemAbe/VMDS','https://huggingface.co/api/datasets/garrying/VMD-D','https://huggingface.co/api/datasets/heziiiii/mmd','https://api.github.com/rate_limit']
u+=['https://api.github.com/search/repositories?per_page=100&q='+urllib.parse.quote(q) for q in ['"MMD" "motion" size:>10000','"VMD" "MikuMikuDance" size:>30000','MMD 舞蹈 size:>10000','MikuMikuDance size:>100000','"MMD" 动作库','VMD motion dataset']]
def run(a):
 i,url=a
 try:
  b=urllib.request.urlopen(url,timeout=12).read();d=json.loads(b);(p/f'list{i}.json').write_bytes(b)
  if i==0:print('carlutic',[(x['name'],x['size']) for x in d if 'motion' in x['name']])
  elif i<=3:print(i,d.get('siblings',[])[:6])
  elif i==4:print(d['resources']['core'])
  else:print(i,[(x['full_name'],x['size']) for x in d.get('items',[]) if x['size']>10000][:34])
 except Exception as e: print(i,e)
with cf.ThreadPoolExecutor(4) as pool:list(pool.map(run,enumerate(u)))
