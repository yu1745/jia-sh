"""Use the original YOLOX and RTMPose on the new 25 Hz video, with a 30 Hz working copy."""
from concurrent.futures import ThreadPoolExecutor
from stress import extract,encode,HERE,W,cv2,np
import subprocess

src=HERE.parent/'BV1axJ969EpA.mp4'
work=W/'dino_new30.mp4'
if not work.exists():
    subprocess.run(['ffmpeg','-loglevel','fatal','-i',str(src),'-vf','fps=30,scale=1536:864:flags=area','-c:v','libx264','-preset','veryfast','-crf','15','-c:a','copy',str(work)],check=True)
cap=cv2.VideoCapture(str(work))
n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
assert 3726<=n<=3728
scores=np.zeros(n);crops=np.zeros((n,3));z=np.zeros((n,17,3));v=np.zeros((n,16,384),np.float16)
with ThreadPoolExecutor(6) as pool:
    for i in range(0,n,48):
        batch=[cap.read()[1] for _ in range(i,min(i+48,n))]
        assert all(im is not None for im in batch)
        ix=[];ims=[]
        for j,res in enumerate(pool.map(extract,batch),i):
            if res is None:continue
            scores[j],crops[j],z[j],rgb=res
            ix.append(j);ims.append(rgb)
        for k in range(0,len(ix),8):
            v[ix[k:k+8]]=encode(np.stack(ims[k:k+8]))
        if i%480==0:print(i,flush=True)
cap.release()
print('detections',sum(scores>0),n,flush=True)
np.savez(W/'dino_new.npz',z=z,v=v,crops=crops,scores=scores)
