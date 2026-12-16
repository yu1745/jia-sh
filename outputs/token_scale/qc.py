from train import *
import cv2
src=json.loads((H/'jobs.json').read_text())
x=np.load(W/'token_scale/rgb.npy',mmap_mode='r')
frames=[]
for i in np.linspace(0,len(src)-1,12,dtype=int):
    im=x[i,12,:,:,:3][:,:,::-1].copy()
    j,u=target(src[i])
    for xy in u[48]:cv2.circle(im,tuple((xy*[112,192]).astype(int)),2,(10,240,240),-1)
    frames.append(im)
cv2.imwrite(str(W/'token_scale/qc.jpg'),np.vstack([np.hstack(frames[i:i+6]) for i in [0,6]]))
