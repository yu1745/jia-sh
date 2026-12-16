"""Standalone NumPy codec. Input N x 17 x 3 VMD-space joint positions, metres, 30 Hz."""
from pathlib import Path
import numpy as np
root=Path(__file__).parent
def encode(j):
    j=np.asarray(j,dtype=np.float32)
    assert j.shape[1:]==(17,3) and len(j)>0 and np.isfinite(j).all()
    n=len(j)
    j=np.pad(j,((0,(-n)%4),(0,0),(0,0)),mode='edge')
    c=(j[:,5:7].mean(1)+j[:,11:13].mean(1))*.5
    with np.load(root/'basis.npz') as m:
        z=((j-c[:,None]).reshape(-1,204)-m['mean'])@m['basis']
    return dict(pose=z,velocity=(np.diff(c,axis=0,prepend=c[:1])*30).reshape(-1,12),origin=c[0],frames=n)
def decode(tokens):
    with np.load(root/'basis.npz') as m:
        x=tokens['pose']@m['basis'].T+m['mean']
    c=tokens['velocity'].reshape(-1,3).cumsum(axis=0,dtype=np.float64)/30+tokens['origin']
    return (x.reshape(-1,17,3)+c[:,None])[:int(tokens['frames'])]
if __name__=='__main__':
    for k in (12,15):
        with np.load(root/f'{k}.npz') as data:
            j=decode(data)
            print(k,j.shape,np.abs(decode(encode(j))-j).max())
