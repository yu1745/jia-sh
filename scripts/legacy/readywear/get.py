import json,struct,requests,pathlib
url='https://raw.githubusercontent.com/mrdoob/three.js/r160/examples/models/gltf/Michelle.glb'
b=requests.get(url).content
print(len(b),b[:8])
if b.startswith(b'glTF'):
 g=json.loads(b[20:20+struct.unpack_from('<I',b,12)[0]])
 print(g.get('extensionsRequired'))
 print([i['name'] for i in g['materials']])
 for i,n in enumerate(g['nodes']):
  if not any(w in n['name'] for w in ['Finger','Hand','Right','Toe','HeadTop']):print(i,n['name'],n.get('translation'),n.get('rotation'),n.get('scale'))
 pathlib.Path('Michelle.glb').write_bytes(b)
