from pathlib import Path
import cv2,numpy as np,onnxruntime as ort,time
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'work'
def session():
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    return ort.InferenceSession(str(W/'rtm.onnx'),opt,providers=['CPUExecutionProvider'])
def detect(s,img):
    h,w=img.shape[:2]
    scale=min(192/w,256/h)
    offset=np.array([96-w*scale/2,128-h*scale/2])
    inp=cv2.warpAffine(img,np.array([[scale,0,offset[0]],[0,scale,offset[1]]]),(192,256),borderMode=cv2.BORDER_REPLICATE)
    inp=(inp[:,:,::-1].astype(np.float32)-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
    x,y=[r[0] for r in s.run(None,{'input':np.ascontiguousarray(inp.transpose(2,0,1)[None])})]
    pts=(np.c_[x.argmax(1),y.argmax(1)]*.5-offset)/scale
    return np.c_[pts,np.minimum(x.max(1),y.max(1))]
if __name__=='__main__':
    s=session()
    for folder in ('rocket_rgb','extra_rgb','variations/1_1385_30'):
        files=sorted((W/folder).rglob('*.jpg'))
        start=time.time()
        rows=[]
        for i,path in enumerate(files):
            d=detect(s,cv2.imread(str(path)))
            if i==0:print(path,d.round(2),flush=True)
            rows.append(d)
        print(folder,len(rows),time.time()-start,flush=True)
        np.savez(W/('rtm_'+folder.split('/')[0]+'.npz'),keypoints=rows,files=[p.relative_to(W/folder).as_posix() for p in files])
