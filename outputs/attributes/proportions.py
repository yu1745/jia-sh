"""Generate adult proportions for Rocketbox rigs. Retarget rest joints, skin, normals and inverse binds together."""
from pathlib import Path
import json, struct
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]/'work/rocket'
DEST=ROOT/'procedural'

def synthesize(key, base, ratios):
    data=(ROOT/(base+'.glb')).read_bytes()
    end=20+struct.unpack_from('<I',data,12)[0]
    doc=json.loads(data[20:end])
    buf=bytearray(data[end+8:])
    nodes=doc['nodes']
    world=np.zeros((len(nodes),4,4))
    parent={}
    def visit(i,mat):
        node=nodes[i]
        t=np.eye(4)
        t[:3,:3]=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()*node.get('scale',[1]*3)
        t[:3,3]=node.get('translation',[0]*3)
        world[i]=mat@t
        for c in node.get('children',[]):
            parent[c]=i
            visit(c,world[i])
    roots=doc['scenes'][0]['nodes']
    for i in roots: visit(i,np.eye(4))
    ids={node['name'].removeprefix('Bip01 '):i for i,node in enumerate(nodes)}
    old=world[:,:3,3].copy()
    new=old.copy()
    # Displace entire branches to keep joints connected, keeping both ankles at rest height.
    def shift(i,d):
        new[i]+=d
        for c in nodes[i].get('children',[]): shift(c,d)
    def extend(b,factor):
        i=ids[b]
        shift(i,(factor-1)*(old[i]-old[parent[i]]))
    for b in ('Spine1','Spine2','Neck'): extend(b,ratios['trunk'])
    for side in ('L ','R '):
        for child,k in [('Calf','thigh'),('Foot','shin'),('Forearm','arm'),('Hand','forearm')]:
            extend(side+child,ratios[k])
        for child,k in [('UpperArm','shoulders'),('Thigh','hips')]:
            i=ids[side+child]
            shift(i,[(ratios[k]-1)*old[i,0],0,0])
    foot=ids['L Foot']
    new[:,1]+=old[foot,1]-new[foot,1]
    # Per-bone rest transforms for linear blend skinning.
    linear=np.tile(np.eye(3),(len(nodes),1,1))
    for side in ('L ','R '):
        for b,c in [('UpperArm','Forearm'),('Forearm','Hand'),('Thigh','Calf'),('Calf','Foot'),('Clavicle','UpperArm')]:
            i,j=ids[side+b],ids[side+c]
            v=old[j]-old[i]
            linear[i]+=np.outer(new[j]-new[i]-v,v)/(v@v)
    for name in ('Pelvis','Spine','Spine1','Spine2'):
        width=ratios['hips'] if name in ('Pelvis','Spine') else ratios['shoulders']
        linear[ids[name]]=np.diag([width,ratios['trunk'],ratios['depth']])
    def view(k):
        a=doc['accessors'][k]
        v=doc['bufferViews'][a['bufferView']]
        assert 'byteStride' not in v and not a.get('normalized',False)
        dtype={5121:'u1',5123:'<u2',5126:'<f4'}[a['componentType']]
        size={'MAT4':16,'VEC3':3,'VEC4':4}[a['type']]
        return np.frombuffer(buf,dtype,count=size*a['count'],offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,size)
    skin,=doc['skins']
    idx=np.array(skin['joints'])
    binds=view(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    assert np.max(abs(np.linalg.inv(binds)[:,:3,3]-old[idx]))<1e-4
    normals=np.linalg.inv(linear).transpose(0,2,1)
    seen=set()
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            a=primitive['attributes']
            if a['POSITION'] in seen: continue
            seen.add(a['POSITION'])
            p,n=view(a['POSITION']),view(a['NORMAL'])
            w=view(a['WEIGHTS_0']).astype(float)
            w/=w.sum(1,keepdims=True)
            joints=idx[view(a['JOINTS_0'])]
            q=np.zeros_like(p,dtype=float)
            normal=np.zeros_like(q)
            for slot,b in enumerate(joints.T):
                weight=w[:,slot,None]
                q+=weight*(new[b]+np.einsum('bij,bj->bi',linear[b],p-old[b]))
                normal+=weight*np.einsum('bij,bj->bi',normals[b],n)
            p[:]=q
            n[:]=normal/np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-9)
            assert np.isfinite(n).all() and np.isfinite(p).all()
            doc['accessors'][a['POSITION']].update(min=p.min(0).tolist(),max=p.max(0).tolist())
    for i,node in enumerate(nodes):
        if i not in parent: node['translation']=new[i].tolist()
        elif 'mesh' not in node:
            j=parent[i]
            node['translation']=np.linalg.solve(world[j,:3,:3],new[i]-new[j]).tolist()
    for i in roots: visit(i,np.eye(4))
    binds[:]=np.linalg.inv(world[idx])
    assert np.max(abs(world[idx]@binds-np.eye(4)))<1e-5
    info=dict(avatar=key,source=base,synthetic=True,ratios=ratios)
    doc['asset']['extras']=info
    js=json.dumps(doc,separators=(',',':')).encode()
    js+=b' '*(-len(js)%4)
    header=struct.pack('<4sIII4s',b'glTF',2,28+len(js)+len(buf),len(js),b'JSON')
    (DEST/(key+'.glb')).write_bytes(header+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
    return info

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261216)
    bases=['01','07','08','03','05','09','m01','m08']
    rows=[]
    for i in range(64):
        scale=rng.uniform(-.05,.05)
        ratios={k:round(1+scale+rng.uniform(-.04,.04),5) for k in ('arm','forearm','trunk','thigh','shin')}
        ratios.update({k:round(rng.uniform(.91,1.09),5) for k in ('shoulders','hips','depth')})
        rows.append(synthesize(f'p{i+1:03}',bases[i%len(bases)],ratios))
    (DEST/'index.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),'generated')
