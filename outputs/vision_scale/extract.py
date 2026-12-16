from pathlib import Path
import sys,json,time,base64,os
H=Path(__file__).resolve().parent; W=H.parents[1]/'work/scale'
sys.path.insert(0,str(H.parent/'training'))
sys.path.insert(0,str(W.parent/'ort12'))
import torch
from rtmpose import detect,session,cv2,np,ort
def pose_session():
    if os.getenv('POSE_CPU')=='1':return session()
    ort.preload_dlls()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    s=ort.InferenceSession(str(W.parent/'rtm.onnx'),opt,providers=[('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC','use_tf32':'0'})])
    assert s.get_providers()[0]=='CUDAExecutionProvider'
    print(torch.cuda.get_device_name(),s.get_providers(),flush=True)
    return s
from dino_backbone import encode
cv2.setNumThreads(1)
def background(c,rng):
    size=960
    bg=np.zeros((size,size,3),np.uint8)
    def color(a,b):return tuple(int(i) for i in rng.integers(a,b,3))
    def line(x,y,u,v,col,w=1):cv2.line(bg,(x,y),(u,v),col,w,cv2.LINE_AA)
    y=490
    if c['bg']=='park':
        bg[:]=(226,201,158)
        for i in range(75):
            x=int(rng.integers(0,960));r=int(rng.integers(28,85))
            line(x,480,x,340,(53,74,87),10)
            cv2.circle(bg,(x,int(rng.integers(270,440))),r,(48,int(rng.integers(73,154)),77),-1)
        bg[y:]=(100,143,120)
        bg[560:710]=(162,168,173)
    else:
        bg[:]=color(105,220)
        for x in range(0,960,126):
            cv2.rectangle(bg,(x,180),(x+110,y-50),color(165,242) if c['bg']=='studio' else color(38,128),-1)
            line(x+55,180,x+55,y-50,(132,134,126),4)
            line(x,310,x+110,310,(132,134,126),4)
        line(0,446,960,446,(71,68,72),6)
        bg[y:]=color(78,168)
        for x in range(-1200,2400,90):line(480,y,x,960,(84,87,116))
        for yy in (505,529,570,632,735,905):line(0,yy,960,yy,(88,89,113))
    return cv2.GaussianBlur(bg,(9,9),2.3)
def composite(c,chunk):
    rng=np.random.default_rng(c['seed'])
    bg=background(c,rng)
    fov=2*np.tan(np.deg2rad(c['fov']/2))
    edge=.5+(c['height']-c['cut'])/(fov*c['distance']) if c['cut']!=None else 1.
    imgs=[]
    for f,gt,png in chunk:
        x,y,w=gt[34:37]
        im=cv2.imdecode(np.frombuffer(base64.b64decode(png),np.uint8),-1)
        assert im.shape==(224,224,4)
        M=np.array([[960*w/224,0,960*(x-w/2)],[0,960*w/224,960*(y-w/2)]])
        b=cv2.warpAffine(bg,M,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
        alpha=im[:,:,3:]/255.
        im=(im[:,:,:3]*alpha+b*(1-alpha)).astype(np.uint8)
        if c['blur']>.25:im=cv2.GaussianBlur(im,(5,5),c['blur'])
        im=(im+rng.normal(0,c['noise'],(224,224,1))).clip(0,255).astype(np.uint8)
        # Sensor edges in fixed camera coordinates, padding outside the frame.
        u=(np.arange(224)/224-.5)*w
        im[(y+u>edge)|(y+u<0)]=32
        im[:,(x+u>1)|(x+u<0)]=32
        imgs.append(cv2.imdecode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,c['quality']])[1],1))
    return np.stack(imgs),edge
if __name__=='__main__':
    ss=pose_session();start=time.time()
    jobs=json.loads((H/'manifest.json').read_text())
    for i,c in enumerate(jobs):
        out=W/(str(c['seed'])+'.npz')
        if out.exists():continue
        src=out.with_suffix('.json')
        for _ in range(180):
            if src.exists():break
            time.sleep(1)
        chunk=json.loads(src.read_text())
        imgs,edge=composite(c,chunk)
        z=np.stack([detect(ss,im) for im in imgs])
        rgb=imgs[:,:,:,::-1].copy()
        feat=np.concatenate([encode(rgb[t:t+13]) for t in (0,13)])
        f,gt,_=zip(*chunk)
        cv2.imwrite(str(out.with_suffix('.jpg')),imgs[10])
        with open(out.with_suffix('.part'),'wb') as h:
            np.savez(h,frames=f,xy=gt,z=z,features=feat,edge=edge)
        os.replace(out.with_suffix('.part'),out)
        if i%10==0:print(i,round(time.time()-start,1),flush=True)

