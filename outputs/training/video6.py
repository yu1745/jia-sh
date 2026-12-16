"""Single-person 30 FPS offline prototype. No VMD or reference pose input."""
import argparse,cv2,onnxruntime as ort,numpy as np
from pathlib import Path
from rtmpose import detect,session,W,HERE
from rtm_eval import load_net,adapt,predict,six
def process(path,prefix,vfov,mode,principal=None):
    fov_mode=mode=="fov"
    fullbody=fov_mode or mode=="fullbody"
    if fullbody:mode="reference"
    video=cv2.VideoCapture(str(path))
    fps=video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or fps<=0:raise ValueError('Cannot read video')
    if abs(fps-30)>.2:raise ValueError('Resample to 30 fps before inference')
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    det=ort.InferenceSession(str(W/'yolox.onnx'),opt,providers=['CPUExecutionProvider'])
    pose=session()
    crops=[];points=[];scores=[];last=None
    pending=[];vis=[]
    if mode in ('fusion','split','depth','reference','visual_depth','matched_depth'):
        from dino_backbone import encode
    while True:
        ok,img=video.read()
        if not ok:break
        h,w=img.shape[:2];r=416/max(h,w)
        arr=np.full((416,416,3),114,np.uint8)
        rw,rh=round(w*r),round(h*r)
        arr[:rh,:rw]=cv2.resize(img,(rw,rh))
        boxes,labels=det.run(None,{'input':np.float32(arr.transpose(2,0,1)[None])})
        b=boxes[0][(labels[0]==0)&(boxes[0,:,4]>.3)]
        if len(b):
            x0,y0,x1,y1,score=b[b[:,4].argmax()]
            last=np.array([(x0+x1)/2,(y0+y1)/2,1.29*max(x1-x0,y1-y0)])/r
        elif last is not None:score=0.
        else:raise ValueError('No person detected at frame 0')
        cx,cy,L=last
        mat=np.array([[L/224,0,cx-L/2],[0,L/224,cy-L/2]])
        crop=cv2.warpAffine(img,mat,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        points.append(detect(pose,crop))
        if mode in ('fusion','split','depth','reference','visual_depth','matched_depth'):
            pending.append(crop[:,:,::-1])
            if len(pending)==8:
                vis.append(encode(np.stack(pending)));pending.clear()
        crops.append([cx,cy,L]);scores.append(score)
    video.release()
    z=np.array(points);crops=np.array(crops)
    if len(z)<17:raise ValueError('Need at least 17 frames')
    factor=np.tan(np.deg2rad(vfov/2))/np.tan(np.deg2rad(17))
    u0,v0=principal if principal is not None else (w/2,h/2)
    box=(crops-[u0,v0,0])/h*factor+[.5,.5,0]
    if mode in ('fusion','pose_mv','split','depth','reference','visual_depth','matched_depth'):
        from multiview import infer,load
        if pending:vis.append(encode(np.stack(pending)))
        features=np.concatenate(vis) if vis else None
        xyz,R=infer(load('fusion' if vis else 'pose'),z,box,features)
        if mode in ('split','depth','reference','visual_depth','matched_depth'):
            from hybrid import models,combine
            xyz,_=combine(models(),z,box)
            if mode=='depth':
                from depth import infer as infer_depth
                new=infer_depth(z,box)
                xyz[:,2]=new
            elif mode in ('reference','visual_depth','matched_depth'):
                from visual_depth import infer as estimate_depth
                xyz[:,2]=estimate_depth(z,box,features,mode='fov' if fov_mode else ('matched' if mode=='matched_depth' else 'visual'))
        if mode=='reference':
            from temporal_ref import correct
            forward,quality,idx=correct(z,box,-xyz[:,2],scores)
            xyz[:,2]=-forward
            np.savetxt(prefix.with_name(prefix.name+'_anchors.csv'),np.c_[np.arange(len(z)),quality,np.isin(np.arange(len(z)),idx)],delimiter=',',header='frame,quality,anchor',comments='')
        gate=np.zeros(len(z))
    elif mode=='hybrid':
        from hybrid import models,combine
        xyz,R=combine(models(),z,box)
        gate=np.zeros(len(z))
    elif mode=='tcn':
        from detector_tcn import load_model,infer
        xyz,R=infer(load_model(),z,box)
        gate=np.zeros(len(z))
    else:
        saved=np.load(HERE/'align.npz')
        uv,gate=adapt(z,box,[saved['full'],saved['upper']],mode)
        xyz,R=predict(load_net(),uv,robust=mode!='direct')
    if fullbody:
        from fullbody import refine
        R,_=refine(R)
    results=six(xyz,R)
    assert np.isfinite(results).all()
    np.savetxt(prefix.with_suffix('.csv'),np.c_[np.arange(len(z)),np.arange(len(z))/fps,results,scores,z[:,11:13,2].mean(1),gate],fmt='%.7f',delimiter=',',header='frame,time_s,x,y,z,roll_deg,pitch_deg,yaw_deg,person_score,hip_score,gate',comments='')
    np.savez_compressed(prefix.with_suffix('.npz'),xyz=xyz,R=R,points=z,crops=crops,box=box,scores=scores)
    print('frames',len(z),'detected',np.count_nonzero(scores),'mean bbox score',np.mean(scores))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('input',type=Path);a.add_argument('output_prefix',type=Path)
    a.add_argument('--vfov',type=float,default=34)
    a.add_argument('--mode',choices=['fov','fullbody','reference','visual_depth','matched_depth','depth','split','fusion','pose_mv','hybrid','tcn','direct','aligned','gate'],default='aligned')
    a.add_argument('--principal',nargs=2,type=float,metavar=('CX','CY'),help='Optical center in pixels for a known fixed crop')
    p=a.parse_args()
    process(p.input,p.output_prefix,p.vfov,p.mode,p.principal)
