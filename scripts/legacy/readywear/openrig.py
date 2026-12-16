import pathlib,struct,json,numpy as np
from ces import *
J=arr(1);W=arr(5)
nodes=[]
def add(name,parent,position):
 i=len(nodes)
 ix[name]=i
 nodes.append(dict(name='mixamorig:'+name,translation=(np.array(position)*100).tolist()))
 if parent:nodes[ix[parent]].setdefault('children',[]).append(i)
 pos[name]=np.array(position)+(pos[parent] if parent else np.zeros(3))
ix={};pos={}
add('Hips',None,[0,1.04,0])
add('Spine','Hips',[0,.135,.006])
add('Spine1','Spine',[0,.095,-.003])
add('Spine2','Spine1',[0,.115,-.004])
add('Neck','Spine2',[0,.17,.002])
add('Head','Neck',[0,.065,.005])
for s,t in [('Left',1),('Right',-1)]:
 add(s+'Eye','Head',[t*.035,.07,.092])
 add(s+'Shoulder','Spine2',[t*.04,.094,0])
 add(s+'Arm',s+'Shoulder',[t*.1,0,0])
 add(s+'ForeArm',s+'Arm',[t*.285,0,0])
 add(s+'Hand',s+'ForeArm',[t*.237,0,0])
 add(s+'UpLeg','Hips',[t*.082,-.067,-.016])
 add(s+'Leg',s+'UpLeg',[0,-.4445,0])
 add(s+'Foot',s+'Leg',[0,-.4445,0])
 add(s+'ToeBase',s+'Foot',[0,-.078,.075])
names=['Hips','Spine','Spine2','Neck','Head']+[s+k for k in ['Arm','ForeArm','Hand','UpLeg','Leg','Foot','ToeBase'] for s in ['Left','Right']]
base=m[:,:3,3][:,[1,2,0]]
target=np.stack([pos[k] for k in names])
def rotation(a,b):
 a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
 x,y,z=np.cross(a,b)
 K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
 return np.eye(3)+K+K@K/(1+a@b)
R=np.tile(np.eye(3),(19,1,1))
for i in [5,6,7,8,11,12,13,14]:
 R[i]=rotation(base[i+2]-base[i],target[i+2]-target[i])
R[9:11]=R[7:9]
def blend(x,normal=False):
 z=x[:,[1,2,0]]
 a=z[:,None,:] if normal else (z[:,None,:]-base[J])*1.23
 r=(R[J]@a[...,None])[...,0]
 if not normal:r+=target[J]
 out=(W[:,:,None]*r).sum(1)
 if normal:out/=np.linalg.norm(out,axis=1,keepdims=True)
 x[:]=out
blend(arr(3));blend(arr(2),True)
for i in [3,2]:
 g['accessors'][i].update(min=arr(i).min(0).tolist(),max=arr(i).max(0).tolist())
ibm=np.tile(np.eye(4),(19,1,1));ibm[:,:3,:3]*=100;ibm[:,:3,3]=-100*target
arr(82)[:]=ibm.transpose(0,2,1).reshape(-1,16)
g['skins']=[dict(joints=[ix[n] for n in names],inverseBindMatrices=82)]
n=len(nodes)
nodes.extend([dict(mesh=0,skin=0,name='Outfit'),dict(scale=[.01]*3,children=[n,0],name='Armature')])
g['nodes']=nodes;g['scenes']=[dict(nodes=[n+1])];g['scene']=0;g.pop('animations',None)
g['asset']['copyright']='Cesium Man (c) 2017 Cesium, CC BY 4.0, adapted skeleton, skin and rest pose; logo excluded'
h=json.dumps(g).encode();h+=b' '*(-len(h)%4)
open('Open.glb','wb').write(struct.pack('<4sIIII',b'glTF',2,len(h)+len(b)+28,len(h),0x4e4f534a)+h+struct.pack('<I4s',len(b),b'BIN\0')+b)
