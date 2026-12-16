"""Paired occlusion diagnostic. Only the detector input is masked, no re-encoding."""
import video6,numpy as np,torch,cv2,csv
from rtmpose import W,HERE
torch.set_num_threads(2)
original=cv2.VideoCapture
class Clip:
    def __init__(self,path):
        self.video=original(path);self.video.set(1,1590);self.n=0
    def __getattr__(self,key):return getattr(self.video,key)
    def read(self):
        if self.n>=180:return False,None
        ok,x=self.video.read();self.n+=1
        if ok and cutoff:x[cutoff:]=0
        return ok,x
cv2.VideoCapture=Clip
ys=[]
for cutoff in [0,520]:
    path=W/f'paired{cutoff}'
    video6.process(HERE.parent/'BV1FyHX6zEUN_0735-0900.mp4',path,34,'reference')
    a=np.load(path.with_suffix('.npz'))
    z=a['points']
    c=np.loadtxt(path.with_suffix('.csv'),delimiter=',',skiprows=1)
    y=c[:,2:8]
    print(cutoff,z[:,[5,6,11,12,13,14,15,16],2].reshape(-1,4,2).mean((0,2)).round(3),np.ptp(y,axis=0).round(2),np.loadtxt(W/f'paired{cutoff}_anchors.csv',delimiter=',',skiprows=1)[:,2].sum(),flush=True)
    ys.append(y)
diff=ys[0]-ys[1]
diff[:,3:]=(diff[:,3:]+180)%360-180
print('change',abs(diff).mean(0))
np.savetxt(HERE/'leg_ablation.csv',np.c_[53+np.arange(180)/30,ys[0],ys[1]],delimiter=',',header='time_s,'+','.join(k+'_'+a for k in ('full','masked') for a in ('x','y','z','roll','pitch','yaw')),comments='')
