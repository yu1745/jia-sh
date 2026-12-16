from boundary import *
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
def runs(split):
 ids=np.load(D/(split+'_ids.npy'));x=np.load(D/(split+'.npy'),mmap_mode='r')
 gap=(ids[1:,0]!=ids[:-1,0])|(np.diff(ids[:,1])!=120)
 step=np.linalg.norm(x[1:,0,:51].reshape(-1,17,3).mean(1)-x[:-1,-1,:51].reshape(-1,17,3).mean(1),axis=1)
 for ix in np.split(np.arange(len(x)),np.where(gap|(step>.22))[0]+1):
  yield *ids[ix[0]],torch.from_numpy(x[ix,:,:51].copy()).view(1,-1,17,3).cuda()
def detector():
 m=Detector().cuda().eval();m.load_state_dict(torch.load(H/'boundaries.pt',weights_only=True));return m
def standard(a):
 return (a-a.mean())/max(.05,a.std())
def profiles(m,x):
 q=m(x)[0].cpu().numpy()
 v=velocity(x)[0].norm(dim=1).cpu().numpy()
 return standard(gaussian_filter1d(q,1.5)),standard(-gaussian_filter1d(v,2))
def pick(a,h=.85):
 peaks=find_peaks(a,height=h,distance=14,prominence=.6)[0]
 return peaks[(peaks>=12)&(peaks<=len(a)-12)]
def get(a,b,h=.85):
 s=pick(a,h)
 q=find_peaks(b,distance=14)[0];q=q[(q>=12)&(q<=len(a)-12)]
 v=np.sort(q[np.argsort(-b[q])[:len(s)]])
 return dict(model=s,valley=v,fixed=np.arange(48,len(a)-11,48),uniform=np.rint(np.linspace(0,len(a),len(s)+2)[1:-1]).astype(int))
def match(a,b,tol):
 i=j=k=0
 while i<len(a) and j<len(b):
  if abs(a[i]-b[j])<=tol:k+=1;i+=1;j+=1
  elif a[i]<b[j]:i+=1
  else:j+=1
 return k,len(a),len(b)
@torch.inference_mode()
def calibrate():
 m=detector();tracks=[profiles(m,x)[0] for _,_,x in runs('dev')]
 for h in [.4,.6,.8,1.,1.2,1.4,1.6]:
  d=np.concatenate([np.diff(np.r_[0,pick(v,h),len(v)]) for v in tracks])
  print(h,len(d),np.percentile(d,[5,25,50,75,95,99]),d.mean(),d.max())
if __name__=='__main__':calibrate()
