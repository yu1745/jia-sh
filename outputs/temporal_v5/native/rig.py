"""Vectorized world-space retargeting for project Rocketbox GLBs and sixh 87-float frames."""
import json,struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def mv(m,v):
    return (m@v[...,None])[...,0]

def align(a,b):
    a,b=np.broadcast_arrays(unit(a),unit(b))
    q=np.concatenate((np.cross(a,b),1+(a*b).sum(-1,keepdims=True)),axis=-1)
    flip=q[...,3]<1e-12
    if np.any(flip):
        v=a[flip]
        q[flip]=np.column_stack((np.cross(v,np.eye(3)[np.argmin(abs(v),axis=-1)]),np.zeros(len(v))))
    return Rotation.from_quat(q).as_matrix()

class Rig:
    def __init__(self,file):
        raw=Path(file).read_bytes()
        assert raw[:4]==b'glTF'
        end=20+struct.unpack_from('<I',raw,12)[0]
        self.data=d=json.loads(raw[20:end])
        self.blob=memoryview(raw)[end+8:]
        self.tree=[]
        self.names={}
        self.orig={}
        def visit(i,parent,mat):
            node=d['nodes'][i]
            name=node.get('name','').replace('Bip01','').replace(' ','').replace('_','')
            local=np.eye(4)
            local[:3,:3]=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()*node.get('scale',1.)
            local[:3,3]=node.get('translation',[0,0,0])
            m=mat@local
            self.tree.append((i,parent,name,m[:3,3].copy()))
            self.orig[name]=m[:3,3].copy()
            self.names[i]=name
            for child in node.get('children',[]):visit(child,i,m)
        for i in d['scenes'][d.get('scene',0)]['nodes']:visit(i,None,np.eye(4))
        assert len(d['skins'])==len(d['meshes'])==1
        self.joints=d['skins'][0]['joints']
        self.joint_ids={j:i for i,j in enumerate(self.joints)}
        # The supplied meshes are in bind-world coordinates.
        bind=np.linalg.inv(self.access(d['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1))
        assert np.allclose(bind[:,:3,3],[self.orig[self.names[j]] for j in self.joints],atol=2e-5)

    def view(self,i):
        v=self.data['bufferViews'][i]
        start=v.get('byteOffset',0)
        return self.blob[start:start+v['byteLength']]

    def access(self,i):
        a=self.data['accessors'][i]
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        dim={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        stride=self.data['bufferViews'][a['bufferView']].get('byteStride',dim*dtype.itemsize)
        v=np.ndarray((a['count'],dim),dtype,buffer=self.view(a['bufferView']),offset=a.get('byteOffset',0),strides=(stride,dtype.itemsize))
        if a.get('normalized'):return v.astype('f')/np.iinfo(dtype).max
        return v

    def matrices(self,data):
        n=len(data)
        o=self.orig
        def pos(k):return data[:,k:k+3]*np.array([.105,.105,-.105])
        def rot(k):return Rotation.from_quat(data[:,k:k+4]*[-1,-1,1,1]).as_matrix()
        root=pos(10)
        pelvis=rot(13);upper=rot(17);chest=upper@rot(21);neck=chest@rot(25)
        delta=dict(Pelvis=pelvis,Spine1=upper,Spine2=chest,Neck=neck,Head=neck@rot(29))
        for side,sign,k in [('L',1,33),('R',-1,60)]:
            sh=chest@rot(k);arm=sh@rot(k+4);elbow=arm@rot(k+8)
            rest=np.array([sign*.814,-.581,0])
            delta[side+'Clavicle']=sh
            def offset(a,b):return o[side+b]-o[side+a]
            delta[side+'UpperArm']=arm@align(offset('UpperArm','Forearm'),rest)
            wrist=align(offset('Forearm','Hand'),rest)
            delta[side+'Forearm']=elbow@wrist
            delta[side+'Hand']=elbow@rot(k+12)@wrist
            hip=root+o['Pelvis']+mv(pelvis,o[side+'Thigh']-o['Pelvis'])
            target=o[side+'Foot']+pos(k+20)-hip
            femur,shin=offset('Thigh','Calf'),offset('Calf','Foot')
            l,m=np.linalg.norm(femur),np.linalg.norm(shin)
            dist=np.clip(np.linalg.norm(target,axis=1,keepdims=True),abs(l-m)+.001,l+m-.0001)
            direction=unit(target);ref=pelvis@rot(k+16)
            bend=unit(np.cross(direction,ref[:,:,0]))
            along=(l*l+dist*dist-m*m)/(2*dist)
            mid=direction*along+bend*np.sqrt(np.maximum(0,l*l-along*along))
            delta[side+'Thigh']=align(mv(ref,femur),mid)@ref
            delta[side+'Calf']=align(mv(ref,shin),direction*dist-mid)@ref
            delta[side+'Foot']=rot(k+23)
        out=np.zeros((n,len(self.joints),4,4),'f')
        out[:,:,3,3]=1
        # A bone without an override inherits the parent's full bind-space skinning transform.
        state={None:(np.eye(3),root)}
        for j,parent,key,origin in self.tree:
            r,t=state[parent]
            if key in delta:
                t=t+mv(r-delta[key],origin)
                r=delta[key]
            state[j]=(r,t)
            if j in self.joint_ids:
                mat=out[:,self.joint_ids[j]]
                mat[:,:3,:3]=r
                mat[:,:3,3]=t
        if not np.isfinite(out).all():raise ValueError('invalid skinning transform')
        return out.transpose(0,1,3,2).copy()

