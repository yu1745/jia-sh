import json,requests,concurrent.futures as cf,pathlib
t=json.load(open('Microsoft-Rocketbox.json'))
url='https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/'+t['sha']+'/'
def get(f):
 r=requests.get(url+f,timeout=40);r.raise_for_status()
 pathlib.Path('rocket/'+f.split('/')[-1]).write_bytes(r.content)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(get,[x['path'] for x in t['tree'] if any(x['path'].startswith('Assets/Avatars/Adults/Female_Adult_'+i+'/') for i in ['02','04']) and x['path'].endswith(('color.tga','02.fbx','04.fbx'))]))

