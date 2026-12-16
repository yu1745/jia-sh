from rig import *
def array(i,g=g,b=b):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']]
 return np.frombuffer(b,dtype={5126:'<f4',5123:'<u2',5121:'u1'}[a['componentType']],offset=v.get('byteOffset',0)+a.get('byteOffset',0),count=a['count']*{'MAT4':16,'VEC3':3,'VEC4':4}[a['type']]).reshape(a['count'],-1)
def binds(g,b):
 return np.linalg.inv(array(6,g,b).reshape(-1,4,4).transpose(0,2,1).astype(float))
old=binds(g,b);new=binds(x,z)
for m,o in [(g,old),(x,new)]:
 print(o[0])
 print([(m['nodes'][n]['name'],np.round(o[i,:3,3],2).tolist()) for i,n in enumerate(m['skins'][0]['joints']) if 'Hand' not in m['nodes'][n]['name'] and 'Right' not in m['nodes'][n]['name']])
print(array(0).min(0),array(0).max(0),g['materials'])
ids=[x['skins'][0]['joints'].index(next(j for j,m in enumerate(x['nodes']) if m['name']==g['nodes'][n]['name'])) for n in g['skins'][0]['joints']]
p=array(0);w=array(4);j=array(3)
ref=new[ids]
d=ref[:,:3,3]-old[:,:3,3]
for k,n in enumerate(g['skins'][0]['joints']):
 name=g['nodes'][n]['name']
 if 'Hand' in name:
  d[k]=d[next(i for i,node in enumerate(g['skins'][0]['joints']) if g['nodes'][node]['name']==name.split('Hand')[0]+'Hand')]
 if 'HeadTop' in name:d[k]=d[5]
 if 'Toe' in name:d[k]=d[next(i for i,node in enumerate(g['skins'][0]['joints']) if g['nodes'][node]['name']==name.split('Toe')[0]+'Foot')]
p[:]+=np.sum(w[:,:,None]*d[j],1)
g['accessors'][0].update(min=p.min(0).tolist(),max=p.max(0).tolist())
array(6)[:]=array(6,x,z)[ids]
g['nodes']=x['nodes'][:67]+[g['nodes'][65],dict(name='Armature',scale=[.01]*3,children=[67,66])]
g['scenes'][0]['nodes']=[68]
g['skins'][0]['joints']=[x['skins'][0]['joints'][i] for i in ids]
g.pop('animations',None)
g['materials'][0]['pbrMetallicRoughness']['metallicFactor']=0.
h=json.dumps(g).encode();h+=b' '*(-len(h)%4)
open('Ready.glb','wb').write(struct.pack('<4sIIII',b'glTF',2,len(h)+len(b)+28,len(h),0x4e4f534a)+h+struct.pack('<I4s',len(b),b'BIN\0')+b)
