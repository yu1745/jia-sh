"""Pack paired motion inputs without positions or rotation labels. Matched eight-second protocol."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
P=W/'token_timing'
A=W/'attributes_v1'

def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)

def local_rot(raw):
    def r(i):
        return Rotation.from_quat(raw[:,i:i+4]*[-1,-1,1,1]).as_matrix()
    waist=r(13).transpose(0,2,1)@r(17)@r(21)
    head=r(25)@r(29)
    return np.concatenate([t[:,:,:2].reshape(-1,6) for t in (waist,head)],-1)

def pack(role):
    ids=np.load(W/'lexicon'/f'{role}_ids.npy')
    src=np.load(W/'lexicon'/f'{role}.npy',mmap_mode='r')
    good=(np.diff(ids[:,0])==0)&(np.diff(ids[:,1])==120)&(np.linalg.norm(src[1:,0,51:54]-src[:-1,-1,51:54],axis=1)<=.15)
    bounds=np.r_[0,np.flatnonzero(~good)+1,len(ids)]
    starts=np.concatenate([np.arange(i*120,(j-2)*120+1,8 if role=='train' else 240,dtype='i')
                           for i,j in zip(bounds,bounds[1:]) if j>=i+2])
    np.save(P/f'{role}_start.npy',starts)
    np.save(P/f'{role}_id.npy',ids[starts//120,0])
    # Attr59 + directions33 + local rotations12. Keep semantic three-axis targets out entirely.
    tmp=P/f'{role}.partial.npy'
    out=np.lib.format.open_memmap(tmp,'w+',np.float16,(len(ids)*120,104))
    speed_hist=np.zeros(20001,np.int64)
    for k in np.unique(ids[:,0]):
        ix=np.flatnonzero(ids[:,0]==k)
        f=(ids[ix,1:]+np.arange(120)).ravel()
        with np.load(A/f'{k}.npz') as a:
            assert np.array_equal(f,a['frame'])
            state=a['state']
            assert a['valid'][:,7:17].mean()>.90
        data=src[ix].reshape(-1,63)
        j=data[:,15:51].reshape(-1,12,3)*np.array([1,1,-1],dtype='f')
        seg=np.concatenate([j[:,2:6]-j[:,:4],j[:,8:12]-j[:,6:10],
            j[:,0:1]-j[:,1:2],j[:,6:7]-j[:,7:8],
            j[:,:2].mean(1,keepdims=True)-j[:,6:8].mean(1,keepdims=True)],1)
        bones=unit(seg)
        if role=='train':
            speed=np.linalg.norm(np.diff(bones,axis=0),axis=-1).mean(-1)*30
            speed_hist+=np.bincount(np.minimum(20000,(speed[np.diff(f)==1]*1000).astype(int)),minlength=20001)
        folder='sixh/motion' if k>=10000 else 'scale10k'
        raw=np.memmap(W/f'{folder}/{k}.raw','f','r').reshape(-1,87)[f]
        block=np.column_stack([state,bones.reshape(-1,33),local_rot(raw)])
        assert np.isfinite(block).all()
        out[(ix[:,None]*120+np.arange(120)).ravel()]=block
    out.flush()
    del out
    tmp.replace(P/f'{role}.npy')
    if role=='train':
        cut=np.searchsorted(np.cumsum(speed_hist),speed_hist.sum()*np.array([.25,.75]))/1000
        np.save(P/'speed.npy',cut)
        print('speed quartiles',cut)
    print(role,len(starts),len(np.unique(ids[starts//120,0])),flush=True)

if __name__=='__main__':
    P.mkdir(exist_ok=True,parents=True)
    for role in ('dev','test','train'): pack(role)
