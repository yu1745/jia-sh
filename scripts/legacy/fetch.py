import requests,struct,hashlib,collections,json,concurrent.futures as cf,pathlib
tree=json.load(open('work/bear0830.json',encoding='utf8'))
def fetch(i):
 name=str(i)+'.vmd'
 url=f"https://raw.githubusercontent.com/bear0830/mmd/{tree['sha']}/{name}"
 b=requests.get(url,timeout=45).content
 assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==next(d['sha'] for d in tree['tree'] if d['path']==name)
 pathlib.Path('outputs/samples/'+name).write_bytes(b)
 print(name,b[:50],collections.Counter(b[j:j+15].split(b'\0')[0].decode('cp932','replace') for j in range(54,54+111*struct.unpack_from('<I',b,50)[0],111)).most_common(25))
 return dict(name=name,url=url,sha256=hashlib.sha256(b).hexdigest())
with cf.ThreadPoolExecutor(3) as pool:
 pathlib.Path('outputs/samples/sources.json').write_text(json.dumps(list(pool.map(fetch,[1,3,12])),indent=2))
