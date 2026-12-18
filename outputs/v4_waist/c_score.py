from dual_train import *
from scipy.ndimage import gaussian_filter1d as gf
from infer import combine
from network import actions,axes
cmix=mix.copy()
assert set(np.flatnonzero(cmix[:,5]))=={7,11,13}
cmix[:,5]=0
def wrap(x):return (x+180)%360-180
def heading(angles):
 # Use the more stable segment when only one twists. Retain shared turns.
 a=np.unwrap(angles.astype(float),axis=1,period=360)
 a[:,:,1]+=360*np.rint((a[:,0,0]-a[:,0,1])/360)[:,None]
 a=gf(a,1.56,axis=1,mode='nearest')
 d=np.gradient(a,axis=1)
 shared=np.where(d[:,:,0]*d[:,:,1]>0,np.sign(d[:,:,0])*np.min(abs(d),axis=2),0)
 energy=gf((d-shared[:,:,None])**2,10,axis=1)
 w=(energy[:,:,1]+1e-6)/(energy.sum(2)+2e-6)
 return a[:,:,1]+w*wrap(a[:,:,0]-a[:,:,1])
def relabel():
 z=np.load(P/'all.npz')
 ix=data['source_rows']
 assert np.array_equal(z['ids'][ix],data['ids'])
 g=heading(z['angles'][ix]);y=labels(data)
 y[:,:,32]=np.sin(np.deg2rad(g));y[:,:,33]=np.cos(np.deg2rad(g))
 y[:,:,39]=g
 # Keep translations in the same local-to-world convention as the frozen decoder.
 y[:,:,34:36]=decode(torch.tensor(y[:,:,:34]),torch.tensor(cmix))[:,:,:2].numpy()
 return y
def check():
 t=np.arange(240)/30;w=30*np.sin(t*2*np.pi);o=t*0;r=170+t*45
 h=heading(np.stack([np.c_[w,o],np.c_[o,w],np.c_[r,r],np.c_[r+w,r]]))
 print('isolated peaks, turn range, mixed median error',abs(h[:2]).max(),np.ptp(h[2]),np.median(abs(wrap(h[3]-r))))
 assert abs(h[:2]).max()<.01 and np.ptp(h[2])>350
 y=relabel()
 assert np.isfinite(y).all()
 print('mix',cmix[:,5].sum())
if __name__=='__main__':check()
