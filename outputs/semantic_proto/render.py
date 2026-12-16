"""Standalone video review for heldout and real clips, with synchronized time traces."""
import sys,json,time,subprocess
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
sys.path.insert(0,str(H.parent/'sixh'))
import ros
cv2.setNumThreads(1)
def col(s):return tuple(bytes.fromhex(s))
ros.colors=[col(t) for t in ('ff625e','55e496','579cff')]
bg=col('0c1521');panel=col('142231');grid=col('2a3d50');low=col('90a5bb')
ink=col('e8f0fa');mint=col('60e4c4');gold=col('f5b86b')
inks=[col(t) for t in ['ff827b','75daa3','7fb4ff','f5b86b','c59dea','68dbe5']]
def label(im,s,x,y,color=ink,scale=.55,center=False):
    if center:x-=cv2.getTextSize(s,0,scale,1)[0][0]/2
    cv2.putText(im,s,(int(x),int(y)),0,scale,color,1,cv2.LINE_AA)
def plate(syn,subtitle):
    a=np.full((720,1280,3),bg,np.uint8)
    for start in [427,850]:
        a[75:457,start:start+405]=panel
    a[477:678,427:1255]=panel
    for px in ([630,1053] if syn else [630]):
        for dim in [0,1]:
            for i in range(-4,5):
                c=np.array([px,330])+ros.P[:,dim]*i*29
                v=ros.P[:,1-dim]*116
                ros.line(a,c-v,c+v,grid,1)
        ros.dot(a,[px,276],4,low)
    page=Image.fromarray(a)
    d=ImageDraw.Draw(page)
    def txt(x,y,s,c=ink,size=18,b=False):
        d.text((x,y),s,fill=c,font=ros.font(size,b),anchor='lm')
    txt(428,36,'语义六轴   /   '+('留出舞蹈' if syn else '真人推理'),ink,23,True)
    txt(708,38,subtitle,low,15)
    txt(445,102,'种子规则' if syn else '模型预测',gold if syn else mint,18,True)
    txt(868,102,'模型预测' if syn else '动作强度',mint,18,True)
    if not syn:
        for i,k in enumerate(['左 / 右顶胸','下蹲','前俯','左 / 右扭身','左 / 右摆臂','上 / 下挥臂']):
            txt(869,156+i*49,k,ink,16)
    txt(430,699,'X 前   Y 左   Z 上      位移为相对幅度，旋转单位为度',low,14)
    if syn:txt(1078,699,'规则',gold,14,True);txt(1163,699,'预测',mint,14,True)
    else:txt(963,699,'正值取前一方向，无真人六轴真值',low,14)
    a=np.array(page)
    for i,k in enumerate(['X','Y','Z','Roll','Pitch','Yaw']):
        y=499+i*31
        label(a,k,445,y+5,inks[i])
        ros.line(a,[600,y],[1230,y],grid,1)
    return a
def frame(template,preds,acts,i,video,t,reference=None):
    a=template.copy()
    a[:,:406]=video
    label(a,'%02d:%05.2f'%(t//60,t%60),1151,44,ink,.68)
    lo=max(0,min(i-120,len(preds)-240))
    for gt,v in ([(True,reference),(False,preds)] if reference is not None else [(False,preds)]):
        origin=np.array([1053 if not gt and reference is not None else 630,276])
        pts=origin+v[:,:3]@ros.P.T*68
        cv2.polylines(a,[np.rint(pts[max(0,i-24):i+1]).astype('i')],False,low,2,cv2.LINE_AA)
        for pos,s,c in ros.axes(a,pts[i],ros.rotation(v[i,3:]),104):
            label(a,s,pos[0],pos[1]+6,c,.61,True)
        y=v[lo:lo+240].copy()
        y[:,5]-=round(y[120,5]/360)*360
        limits=np.array([1.,1.,1.,48.,85.,180.])
        for k in range(6):
            row=499+31*k
            line=np.column_stack([600+np.arange(240)*630/239,row-np.clip(y[:,k]/limits[k],-1,1)*14])
            color=inks[k] if reference is None else gold if gt else mint
            cv2.polylines(a,[np.rint(line).astype('i')],False,color,1 if gt else 2,cv2.LINE_AA)
            if not gt:
                val=v[i,k] if k!=5 else (v[i,k]+180)%360-180
                label(a,('%+.2f' if k<3 else '%+.1f')%val,543,row+5,ink,.48,True)
    xx=int(600+(i-lo)*630/239)
    ros.line(a,[xx,482],[xx,671],ink,1)
    if reference is None:
        for h,k in enumerate([0,3,4,7,11,12]):
            z=acts[i,k];y=156+h*49
            ros.line(a,[990,y],[1164,y],grid,6)
            ros.line(a,[1077,y-7],[1077,y+7],low,1)
            if abs(z)>.01:ros.line(a,[1077,y],[1077+84*z,y],mint if z>0 else gold,6)
            label(a,'%+.2f'%z,1180,y+5,ink,.49)
    return a
def pipe(name,src=None):
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-']
    if src:cmd+=['-i',str(src),'-map','0:v','-map','1:a?','-c:a','aac','-b:a','160k','-shortest']
    return subprocess.Popen(cmd+['-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','19','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(H/(name+'.mp4'))],stdin=subprocess.PIPE)
def synthetic():
    d=np.load(H/'prediction.npz')
    out=pipe('heldout')
    for num,(i,description) in enumerate([(3,'左右摆臂'),(31,'上下挥臂'),(22,'下蹲'),(61,'转身'),(31+65,'上下挥臂  ·  02'),(31+130,'上下挥臂  ·  04')]):
        k=d['ids'][i]
        if i<65:
            x=np.load(W/f'distill/full/{k}.npy').reshape(60,192,112,4,3).transpose(0,3,1,2,4).reshape(240,192,112,3)
        else:
            av='02' if i<130 else '04'
            x=np.load(W/f'pure/held/{k}_{av}.npy')
        template=plate(True,description+'    /    VMD '+str(k))
        for t,v in enumerate(x):
            img=frame(template,d['pred'][i],None,t,cv2.resize(v,(406,720)),t/30,d['gt'][i])
            if t==90:cv2.imwrite(str(H/f'held{num}.jpg'),img[:,:,::-1])
            out.stdin.write(img.tobytes())
    out.stdin.close();assert out.wait()==0
def real():
    for name,file,flt,title,moment in [
        ('first',H.parent/'BV1FyHX6zEUN_0330-0500.mp4','','03:30 – 05:00',48.9),
        ('second',H.parent/'BV1FyHX6zEUN_0735-0900.mp4','','07:35 – 09:00',55.3),
        ('wide',W/'dino_new30.mp4','crop=594:864:471:0,pad=594:1056:0:96:color=0x808080,','横屏全身  /  中心裁剪',38),
        ('occlusion',H.parent/'BV1rRhGekE4N.mp4','crop=360:480:246:0,pad=360:640:0:0:color=0x808080,','下半身出画  /  压力测试',20)]:
        if len(sys.argv)>2 and name not in sys.argv[2:]:continue
        src=H/f'real/{name}.npz'
        if not src.exists():continue
        d=np.load(src)
        v=d['axes'];act=d['strength']
        template=plate(False,title)
        p=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(file),'-vf',flt+'scale=406:720','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
        out=pipe('real/'+name,file)
        for i in range(len(v)):
            clip=np.frombuffer(p.stdout.read(406*720*3),'u1').reshape(720,406,3)
            img=frame(template,v,act,i,clip,i/30)
            if i==round(30*moment):cv2.imwrite(str(H/f'real/{name}.jpg'),img[:,:,::-1])
            out.stdin.write(img.tobytes())
        out.stdin.close();p.stdout.close()
        assert p.wait()==0 and out.wait()==0
        print('rendered',name,len(v),flush=True)
if __name__=='__main__':
    if 'real' in sys.argv:real()
    else:synthetic()
