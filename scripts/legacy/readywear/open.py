import requests,concurrent.futures as cf
repos=['Quaternius/Universal-Base-Characters','gdquest-demos/godot-4-3d-third-person-controller','KayKit-Game-Assets/KayKit-Character-Pack-Adventurers-1.0','godotengine/godot-demo-projects','nirholas/three.ws','KhronosGroup/glTF-Sample-Assets']
def get(repo):
 try:
  r=requests.get(f'https://api.github.com/repos/{repo}/git/trees/HEAD?recursive=1',timeout=12);print(repo,r.status_code)
  if r.ok:
   open(repo.split('/')[1]+'.json','wb').write(r.content)
   print(repo,[(x['path'],x.get('size')) for x in r.json()['tree'] if ('quaternius' in x['path'].lower() or 'characters.json' in x['path'] or x['path'].endswith('.glb')) and (repo!=repos[-1] or 'Man' in x['path'] or 'Human' in x['path'] or 'Soldier' in x['path'])][:15])
 except Exception as e: print(e)
with cf.ThreadPoolExecutor(6) as pool:list(pool.map(get,repos))
