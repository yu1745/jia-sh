from rtmpose import detect,W,HERE
import cv2,numpy as np,onnxruntime as ort,time
from concurrent.futures import ThreadPoolExecutor
from dino_backbone import encode
cv2.setNumThreads(1)
opt=ort.SessionOptions();opt.intra_op_num_threads=1
def net(name):return ort.InferenceSession(str(W/name),opt,providers=['CPUExecutionProvider'])
det=net('yolox.onnx');pose=net('rtm.onnx')
def extract(img):
    h,w=img.shape[:2];r=416/max(h,w)
    arr=np.full((416,416,3),114,np.uint8)
    rw,rh=round(w*r),round(h*r)
    arr[:rh,:rw]=cv2.resize(img,(rw,rh))
    boxes,labels=det.run(None,{'input':np.float32(arr.transpose(2,0,1)[None])})
    b=boxes[0][(labels[0]==0)&(boxes[0,:,4]>.3)]
    if not len(b):return None
    x0,y0,x1,y1,score=b[b[:,4].argmax()]
    cx,cy,L=np.array([(x0+x1)/2,(y0+y1)/2,1.29*max(x1-x0,y1-y0)])/r
    mat=np.array([[L/224,0,cx-L/2],[0,L/224,cy-L/2]])
    crop=cv2.warpAffine(img,mat,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    return score,[cx,cy,L],detect(pose,crop),crop[:,:,::-1]
cap=cv2.VideoCapture(str(HERE.parent/'BV1rRhGekE4N.mp4'))
n=8880
z=np.zeros((n,17,3));scores=np.zeros(n);crops=np.zeros((n,3));dark=np.zeros(n)
v=np.zeros((n,16,384),np.float16)
start=time.time()
with ThreadPoolExecutor(7) as pool:
 for i in range(0,n,48):
    batch=[]
    for j in range(i,min(i+48,n)):
        ok,img=cap.read();assert ok
        dark[j]=(img[80::8,60:790:8].max(2)<25).mean()
        batch.append(img)
    ix=[];ims=[]
    for j,res in enumerate(pool.map(extract,batch),i):
        if res is None:continue
        scores[j],crops[j],z[j],rgb=res
        ix.append(j);ims.append(rgb)
    for k in range(0,len(ix),8):
        v[ix[k:k+8]]=encode(np.stack(ims[k:k+8]))
    if i%480==0:print(i,round(time.time()-start,1),flush=True)
cap.release()
np.savez(W/'leginputs.npz',z=z,scores=scores,crops=crops,dark=dark,v=v)
print('done',round(time.time()-start,1))
