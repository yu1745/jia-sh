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
from multiview import infer,load,target,torch
from hybrid import models,combine
from visual_depth import infer as depth
from temporal_ref import correct
from fullbody import refine
from rtm_eval import six
import csv
torch.set_num_threads(2)
net=load();nets=models()
folder=W/'stress'
def read(path):return extract(cv2.imread(str(path)))
def run(f,d,m,pool):
    paths=[folder/f'{f}_{d}_{m}_{i}.jpg' for i in range(100)]
    items=list(pool.map(read,paths))
    n=sum(x is not None for x in items)
    assert items[0] is not None
    for i,x in enumerate(items):
        if x is None:items[i]=items[i-1]
    scores,c,z,rgb=map(np.stack,zip(*items))
    v=np.concatenate([encode(rgb[t:t+8]) for t in range(0,len(rgb),8)])
    b=(c-[384,384,0])/768+[.5,.5,0]
    _,r=infer(net,z,b,v);r,_=refine(r)
    p,_=combine(nets,z,b)
    forward,q,anchors=correct(z,b,-depth(z,b,v),scores)
    p[:,2]=-forward
    origin,A=target(15,np.arange(f,f+100),0)
    y=six(p,r);truth=six(origin,A)
    err=np.degrees(np.arccos(np.clip(((r*A).sum((1,2))-1)/2,-1,1)))
    yaw=abs((y[:,5]-truth[:,5]+180)%360-180)
    np.savez(folder/f'{f}_{d}_{m}.npz',z=z,c=c,y=y,truth=truth,err=err,yaw=yaw,scores=scores)
    return [f,d,m,n,*abs(y[:,:3]-truth[:,:3]).mean(0),err.mean(),yaw.mean(),z[:,11:13,2].mean(),len(anchors),err[40:61].mean(),z[40:61,11:13,2].mean()]
if __name__=='__main__':
    rows=[]
    with ThreadPoolExecutor(7) as pool:
        for f in (300,1800,3960):
            for d in (0,1):
                for m in (0,1):
                    r=run(f,d,m,pool);rows.append(r);print(np.round(r,3),flush=True)
    with open(HERE/'stress.csv','w',newline='') as h:
        writer=csv.writer(h);writer.writerow(['start','black','obstacle','detections','x','y','z','rotation','yaw','hip_score','anchors','mid_rotation','mid_hip']);writer.writerows(rows)
    for r in np.array(rows).reshape(3,4,-1).mean(0):print('mean',r.round(3))
