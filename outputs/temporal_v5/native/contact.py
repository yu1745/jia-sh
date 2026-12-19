"""Calibrate ground contact from the actual skinned shoes. Preserve the airborne intervals."""
import numpy as np
from scipy.spatial.transform import Rotation

def align_targets(rig,data):
    """Reduce shared horizontal IK drift only when BOTH legs cannot reach.

    The per-leg IK solver clips leg length but cannot resolve a common offset
    in the source ankle tracks. Keep relative foot spread and vertical motion.
    """
    o=rig.orig
    scale=np.array([.105,.105,-.105])
    pelvis=Rotation.from_quat(data[:,13:17]*[-1,-1,1,1]).as_matrix()
    root=data[:,10:13]*scale
    lengths=[];vectors=[]
    for side,k in [('L',53),('R',80)]:
        hip,knee,ankle=[o[side+name] for name in ('Thigh','Calf','Foot')]
        lengths.append(np.linalg.norm(hip-knee)+np.linalg.norm(knee-ankle))
        pivot=root+o['Pelvis']+pelvis@(hip-o['Pelvis'])
        vectors.append(data[:,k:k+3]*scale+ankle-pivot)
    legs=np.stack(vectors,axis=1)
    ratio=(np.linalg.norm(legs,axis=2)/lengths).min(axis=1)
    horizontal=legs[:,:,[0,2]]
    drift=horizontal.mean(axis=1)
    direction=drift/np.maximum(np.linalg.norm(drift,axis=1,keepdims=True),1e-6)
    shared=(horizontal*direction[:,None,:]).sum(2).min(1)
    # Preserve a normal lean. Opposing kicks and single support are left alone.
    t=np.clip((ratio-1.08)/.16,0,1)
    amount=np.maximum(shared-.16,0)*t*t*(3-2*t)
    if not amount.any():return data,amount
    fixed=data.copy()
    shift=direction*amount[:,None]/scale[[0,2]]
    for k in (53,80):fixed[:,[k,k+2]]-=shift
    return fixed,amount

def prepare(rig):
    # Precompute sparse linear blend weights for the bottoms of the shoes.
    for p in rig.data['meshes'][0]['primitives']:
        if 'body' not in rig.data['materials'][p['material']]['name']:continue
        attr=p['attributes']
        pos=rig.access(attr['POSITION'])
        select=pos[:,1]<.145
        xyz=pos[select].copy()
        idx=rig.access(attr['JOINTS_0'])[select].astype(int)
        w=rig.access(attr['WEIGHTS_0'])[select].copy()
        w/=w.sum(1,keepdims=True)
        bones=np.unique(idx[w>0])
        basis=np.zeros((len(xyz),len(bones),4),'f')
        for col,b in enumerate(bones):
            weight=np.sum(w*(idx==b),axis=1)
            basis[:,col,:3]=weight[:,None]*xyz
            basis[:,col,3]=weight
        groups=[np.where(((xyz[:,0]>0)==left)&((xyz[:,2]>0)==toe))[0]
                for left in (True,False) for toe in (False,True)]
        assert all(len(s)>8 for s in groups)
        return bones,basis.reshape(len(xyz),-1),groups
    raise ValueError('Missing skinned shoe geometry')

def ground(rig,mat,data,*,preserve=False):
    if not hasattr(rig,'soles'):rig.soles=prepare(rig)
    bones,basis,groups=rig.soles
    # Matrices are stored transposed for GLSL. Use the same skinning as the draw.
    points=basis@mat[:,bones,:,:3].reshape(len(mat),-1,3)
    y=points[:,:,1]
    low=y.min(1)
    # Estimate the rest offset from the whole clip. Never pin both shoes in a jump.
    motion=np.minimum(data[:,54],data[:,81])*.105
    base=np.clip(np.percentile(motion,25),-.015,.015)
    lift=np.maximum(motion-base,0)
    # Air is supported by simultaneous elevation of the motion targets and shoe mesh.
    t=np.clip((lift-.022)/.055,0,1)
    air=t*t*(3-2*t)
    gap=np.maximum(0,np.minimum(low,lift+.018))*air
    # Explicit-support trajectories already solve their world height, including
    # knee/palm support and flight. Do not ground them again at the shoe.
    correction=np.zeros_like(low) if preserve else gap-low
    mat[:,:,3,1]+=correction[:,None]
    points[:,:,1]+=correction[:,None]
    # Four sole centers, weighted toward the lowest vertices, soften toe/heel transitions.
    centers=np.zeros((len(data),4,4),'f')
    for j,g in enumerate(groups):
        xyz=points[:,g]
        h=xyz[:,:,1].min(1)
        w=np.exp(-55*(xyz[:,:,1]-h[:,None]))
        centers[:,j,:3]=(xyz*w[:,:,None]).sum(1)/w.sum(1)[:,None]
        centers[:,j,1]=h
    return centers,dict(before=low,after=points[:,:,1].min(1),correction=correction,lift=lift)
