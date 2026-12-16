"""Synchronous ROS panels with the same scale, camera and timeline for both arms."""
from render_real import (np,cv2,Image,ImageDraw,font,subprocess,sys,w,o,line,trace,axes,rotation,P,
                         col,colors,bg,white,teal,muted,border,grid)
from pathlib import Path

root=o/'dino_ab'
names={'real90':o/'BV1FyHX6zEUN_0330-0500.mp4','real85':o/'BV1FyHX6zEUN_0735-0900.mp4',
       'legs':o/'BV1rRhGekE4N.mp4','new':w/'dino_new30.mp4'}
c1,c2=teal,col('ffbf78')
H=720;W=520
def txt(img,s,x,y,color=white,size=.6,wide=1,center=False):
    face=cv2.FONT_HERSHEY_DUPLEX
    (width,height),_=cv2.getTextSize(s,face,size,wide)
    if center:x-=width/2
    cv2.putText(img,s,(round(x),round(y+height/2)),face,size,color,wide,cv2.LINE_AA)

def backdrop(wide):
    panel=np.full((H,2*W,3),bg,np.uint8)
    for k,color in enumerate([c1,c2]):
        b=k*W
        win=panel[70:440,b:b+W]
        for i in range(-24,25):
            for j in [0,1]:
                a=[W/2,179]+P[:,j]*i*29
                v=P[:,1-j]*1500
                line(win,a-v,a+v,border if not i else grid,1)
        line(panel,[b,0],[b,H],border)
        line(panel,[b+20,0],[b+W-20,0],color,6)
        line(panel,[b+20,440],[b+W-20,440],border)
        for j in range(2):
            y=593+73*j
            cv2.rectangle(panel,(b+125,y-29),(b+W-22,y+29),col('122338'),-1)
            line(panel,[b+125,y],[b+W-22,y],grid)
    im=Image.fromarray(panel);d=ImageDraw.Draw(im)
    def label(x,y,s,c,size,b=False):d.text((x,y),s,font=font(size,b),fill=c,anchor='lm')
    for k,color in enumerate([c1,c2]):
        b=k*W
        label(b+21,36,['A    RTMPose','B    RTMPose  +  DINOv2'][k],color,24,True)
        label(b+391,38,'髋部六轴',muted,18)
        for i,t in enumerate(['X 前','Y 左','Z 上','侧倾','俯仰','偏航']):
            label(b+21+(i%3)*161,471+(i//3)*43,t,colors[i%3],18,True)
        label(b+21,590,'偏航 (°)',muted,17,True)
        label(b+21,664,'前后 (X)',muted,17,True)
    panel=np.array(im)
    if not wide:return panel,None
    im=Image.new('RGB',(768,288),bg);d=ImageDraw.Draw(im)
    label(26,38,'双路对照    /    同一组人体关键点',white,24,True)
    label(26,91,'偏航角差 (°)',muted,19,True)
    label(281,91,'前后位移差 (MMD)',muted,19,True)
    label(580,91,'时间',muted,19,True)
    label(26,203,'右侧为归一化位移，30 秒回中。两条曲线显示最近 6 秒。',muted,18)
    label(26,243,'两组预测的差值仅表示分歧，不代表真实误差。',muted,18)
    return panel,np.array(im)

def render(name,preview=False):
    d=np.load(root/(name+'.npz'));valid=d['valid'];seg=d['seg']
    raw=np.stack([d['pose'],d['fusion']])
    data=np.stack([d['pose_norm'],d['fusion_norm']])
    data[:,~valid]=np.nan
    n=len(valid);wide=name in ('new','legs')
    pts=data[:,:,:3]@P.T*57+[W/2,249]
    base,info=backdrop(wide)
    xs=np.arange(n)
    prev=np.maximum.accumulate(np.where(valid & np.r_[False,seg[1:]==seg[:-1]] & np.r_[False,valid[:-1]],0,xs))
    buf=np.full((H,2*W+768*wide,3),bg,np.uint8)
    dest=root/(name+'_compare.mp4')
    if wide:
        vf='[1:v]settb=1/30,setpts=N,scale=768:432[orig];[0:v][orig]overlay=0:0:shortest=1[v]'
    else:
        vf='[1:v]settb=1/30,setpts=N,scale=406:720,setsar=1[orig];[orig][0:v]hstack=shortest=1[v]'
    if not preview:
        pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{buf.shape[1]}x720','-r','30','-i','-','-i',str(names[name]),
              '-filter_complex',vf,'-map','[v]','-map','1:a:0','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','18','-b:v','0','-pix_fmt','yuv420p',
              '-c:a','aac','-b:a','160k','-t',str(n/30),'-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    panel=buf[:,-2*W:]
    for i in ([453] if preview else range(n)):
        panel[:]=base
        clock=f'{i//1800:02}:{i/30%60:05.2f}'
        if wide:
            buf[432:,:768]=info
            txt(buf,clock,578,572,white,.95,2)
            if valid[i]:
                txt(buf,f'{abs((raw[0,i,5]-raw[1,i,5]+180)%360-180):.1f}',27,572,white,1.08,2)
                txt(buf,f'{abs(raw[0,i,0]-raw[1,i,0]):.2f}',284,572,white,1.08,2)
        else:
            txt(panel,clock,20,90,muted,.55)
            txt(panel,'6 s',W+448,90,muted,.55)
        a=max(prev[i],i-179);start=max(prev[i],i-89)
        if valid[i]:
            for k,c in enumerate([c1,c2]):
                b=W*k;tile=panel[:,b:b+W]
                p=pts[k,i];foot=[W/2,249]+P[:,:2]@data[k,i,:2]*57
                line(tile,foot,p,muted)
                trace(tile,pts[k,start:i+1],c,2)
                for pos,s,t in axes(tile,p,rotation(data[k,i,3:]),82):
                    txt(tile,s,*pos,bg,.59,4,True);txt(tile,s,*pos,t,.59,1,True)
                for j,v in enumerate(data[k,i]):
                    txt(tile,f'{v:+.2f}' if j<3 else f'{v:+.1f}',82+(j%3)*161,471+j//3*43,white,.59)
            for j,axis in enumerate([5,0]):
                u=data[:,a:i+1,axis].copy()
                if axis==5:u[1]-=360*round((u[1,0]-u[0,0])/360)
                y=593+j*73-(u-(u.min()+u.max())*.5)*50/max(np.ptp(u),30 if axis==5 else .3)
                x=np.arange(a-i,1)*2.06+W-24
                for k,c in enumerate([c1,c2]):
                    trace(panel,np.stack([x+k*W,y[k]],1),c,2)
                    cv2.circle(panel,(int(x[-1]+k*W),round(y[k,-1])),3,white,-1)
        else:
            for k in range(2):txt(panel,'NO TRACK',k*W+W/2,245,muted,.85,1,True)
        line(panel,[0,716],[round(2*W*i/(n-1)),716],teal,3)
        if preview:
            cap=cv2.VideoCapture(str(names[name]));cap.set(1,i);_,frame=cap.read();cap.release()
            if wide:buf[:432,:768]=cv2.resize(frame,(768,432))
            else:buf=np.hstack([cv2.resize(frame,(406,720)),panel])
            cv2.imwrite(str(root/(name+'.jpg')),buf)
        else:pipe.stdin.write(memoryview(buf))
    if not preview:
        pipe.stdin.close();assert pipe.wait()==0
        print(dest,flush=True)

if __name__=='__main__':
    for name in sys.argv[1:]:
        if name in names:render(name,'--preview' in sys.argv)
