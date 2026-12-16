"""30 Hz offline full-body postprocessing. Smooth only fast turns on the quaternion sphere."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
def speed(R):
    return np.rad2deg(np.arccos(np.clip(((R[1:]*R[:-1]).sum((1,2))-1)/2,-1,1)))
def refine(R):
    q=Rotation.from_matrix(R).as_quat()
    # Resolve antipodal quaternion signs, preserving complete revolutions.
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
    omega=speed(R.astype(float))
    peak=maximum_filter1d(np.maximum(np.r_[0,omega],np.r_[omega,0]),9)
    weight=gaussian_filter1d(np.clip((peak-14)/15,0,1),2,mode='nearest')
    weight*=np.clip(np.minimum(np.arange(len(R)),np.arange(len(R))[::-1])/4,0,1)
    smooth=gaussian_filter1d(q,2.1,axis=0,mode='nearest')
    q2=q+weight[:,None]*(smooth-q)
    out=R.copy()
    active=weight>1e-5
    if active.any():out[active]=Rotation.from_quat(q2[active]).as_matrix()
    return out,weight
