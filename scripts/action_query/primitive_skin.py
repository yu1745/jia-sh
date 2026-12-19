"""Calibrate support targets on each scaled rig and validate after native skinning."""
import numpy as np
from scipy.spatial.transform import Rotation
from functools import lru_cache
from primitive_stream import skeleton

@lru_cache(maxsize=10)
def body_mesh(body):
    rig=skeleton(body)
    p=next(p for p in rig.data['meshes'][0]['primitives']
           if 'body' in rig.data['materials'][p['material']]['name'])
    a=p['attributes']
    v=rig.access(a['POSITION']).copy()
    j=rig.access(a['JOINTS_0']).astype(int)
    weight=rig.access(a['WEIGHTS_0']).copy()
    weight/=weight.sum(1,keepdims=True)
    keep=(v[:,1]<.64)|(np.abs(v[:,0])>.42)
    xyz=np.c_[v[keep],np.ones(keep.sum(),'f')]
    groups={}
    for s,sign in [('L',1),('R',-1)]:
        side=xyz[:,0]*sign>0
        groups[s+'Foot']=side&(xyz[:,1]<.145)
        groups[s+'Calf']=side&(np.abs(xyz[:,1]-.50)<.13)
        groups[s+'Hand']=side&(np.abs(xyz[:,0])>.51)&(xyz[:,1]>.8)
    from scipy.sparse import csr_matrix
    i,jj=np.nonzero(weight[keep]>0)
    val=(weight[keep][i,jj,None]*xyz[i]).ravel()
    cols=(4*j[keep][i,jj,None]+np.arange(4)).ravel()
    basis=csr_matrix((val,(np.repeat(i,4),cols)),shape=(len(xyz),4*len(rig.joints)))
    return xyz,basis,groups

def calibration(cfg,rig):
    v,_,groups=body_mesh(cfg['body'])
    o=rig.orig
    leg,upper,width=cfg['factors']
    # Mesh-specific forefoot clearance when kneeling on the toes.
    foot=v[groups['LFoot'],:3]*[width,leg,1.]
    toe=-Rotation.from_euler('x',66,degrees=True).apply(foot-o['LFoot'])[:,1].min()
    sole=-foot[:,1].min()
    # Bind envelopes differ by garment. Values fitted to the *skinned*
    # knee at 90-130 deg flexion. The long hem on 02 has no stable fit.
    knee={'01':.037,'02':.117,'03':.055,'04':.063,
          '05':.032,'07':.036,'08':.022,'09':.034}[cfg['body']]
    # In a tabletop, keep the wrist inside both arms' reach as limb lengths vary.
    arm=sum(np.linalg.norm(o['L'+a]-o['L'+b]) for a,b in [('UpperArm','Forearm'),('Forearm','Hand')])
    length=np.linalg.norm(o['LThigh']-o['LCalf'])
    p=Rotation.from_euler('x',101,degrees=True).apply(o['Spine1']-o['Pelvis'])
    angles=np.linspace(92,126,69)
    offset=Rotation.from_euler('x',angles[:,None],degrees=True).apply(o['LUpperArm']-o['Spine1'])
    dy=length+knee+p[1]+offset[:,1]-.045
    pitch=angles[np.argmin(abs(dy-.85*arm))]
    return dict(sole=float(sole),knee=knee,toe=float(toe),table_pitch=float(pitch),stance=-.021)

def clearance(body,mat):
    _,basis,groups=body_mesh(body)
    heights=(basis@mat[:,:,:,1].reshape(len(mat),-1).T).T
    return {'any':heights.min(1),**{k:heights[:,mask].min(1) for k,mask in groups.items()}}
