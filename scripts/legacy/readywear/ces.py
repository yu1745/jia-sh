from rig import read
import numpy as np
g,b=read('CesiumMan.glb')
def arr(i):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];return np.frombuffer(b,dtype={5126:'<f4',5123:'<u2',5121:'u1'}[a['componentType']],offset=v.get('byteOffset',0)+a.get('byteOffset',0),count=a['count']*{'MAT4':16,'VEC3':3,'VEC4':4}[a['type']]).reshape(a['count'],-1)
m=np.linalg.inv(arr(82).reshape(-1,4,4).transpose(0,2,1))
for k,j in enumerate(g['skins'][0]['joints']):print(k,g['nodes'][j]['name'],m[k,:3,3])
print(g['nodes'][:3],g['accessors'][1],g['accessors'][3],g['materials'])
print(g['images'])
