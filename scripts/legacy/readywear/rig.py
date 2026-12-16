import json,numpy as np,struct
def read(path):
 b=open(path,'rb').read()
 n=struct.unpack_from('<I',b,12)[0]
 return json.loads(b[20:20+n]),bytearray(b[28+n:])
g,b=read('Michelle.glb')
x,z=read('../Xbot.glb')
if __name__=='__main__':
 for m in [g,x]:
  print(m['skins'][0],m['nodes'][-2:],m['scenes'])
  print(m['meshes'][0]['primitives'][0])
  print(m['accessors'][m['skins'][0]['inverseBindMatrices']])
  print([n['name'] for n in m['nodes']])
