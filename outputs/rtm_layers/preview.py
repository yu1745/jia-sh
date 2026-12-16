"""Short synchronized inspection reel. Only rotations are shown on real clips."""
from pathlib import Path
import sys,subprocess
import numpy as np,cv2
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent
sys.path.append(str(H.parent/'training'))
from render_real import rotation,axes,font,white,muted,teal,colors,col,line,trace,bg,border
from evaluate import yaw,wrap
W=H.parents[1]/'work';O=H.parent
clips={'real90':O/'BV1FyHX6zEUN_0330-0500.mp4','real85':O/'BV1FyHX6zEUN_0735-0900.mp4',
       'new':W/'dino_new30.mp4','legs':O/'BV1rRhGekE4N.mp4'}
cases=[('real90',9,'全身第一段  /  转身'),('real85',53,'全身第二段  /  转身'),
       ('new',26,'新视频  /  低姿态'),('new',104,'新视频  /  侧身'),
       ('legs',206,'下肢出画  /  侧身'),('legs',260,'下肢出画  /  跳变复查')]

def text(im,x,y,s,c=white,scale=.65,width=1,center=False):
    f=cv2.FONT_HERSHEY_DUPLEX
    (w,h),_=cv2.getTextSize(s,f,scale,width)
    if center:x-=w/2
    cv2.putText(im,s,(round(x),round(y+h/2)),f,scale,c,width,cv2.LINE_AA)

def backdrop(label,wide,titles):
    a=Image.new('RGB',(1536,840),bg);d=ImageDraw.Draw(a)
    def tag(x,y,s,c=white,sz=20):d.text((x,y),s,font=font(sz,True),anchor='lm',fill=c)
    tag(23,32,label,white,23);tag(594,32,'RTMPose    /    髋部朝向',teal,21)
    tag(1112,32,'X 前',colors[0]);tag(1244,32,'Y 左',colors[1]);tag(1376,32,'Z 上',colors[2])
    if wide:
        tag(22,496,'同一人体框   ·   同一时序窗口',teal,24)
        tag(22,556,'下方曲线显示 5 秒内的偏航角。',white,20)
        tag(22,603,'灰线标记当前帧，四图使用相同刻度。',white,20)
        tag(22,684,'真人片段无逐帧真值，仅作目视比较。',muted,18)
    for k,title in enumerate(titles):
        x=582+472*(k%2);y=69+379*(k//2)
        d.rounded_rectangle((x,y,x+456,y+364),radius=12,fill=col('122338'))
        tag(x+18,y+28,title,white if not k else teal,20)
        tag(x+306,y+27,'偏航',muted,17)
        for r in range(-10,11):
            for u in (-1,1):
                poly=[(x+j,y+154+18*r+u*.36*(j-226)) for j in range(10,448,5) if 49<154+18*r+u*.36*(j-226)<263]
                if len(poly)>1:d.line(poly,fill=col('203348'))
        d.line((x+15,y+270,x+440,y+270),fill=border)
    return np.array(a)

def render(directory=H,modes='ABCD',titles=('A   仅关键点','B   关键点 + SimCC','C   关键点 + 关节嵌入','D   关键点 + 空间网格'),cases=cases,cut=None):
    command=['ffmpeg','-hide_banner','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1536x840','-r','30','-i','-']
    filters=[]
    for j,(nm,sec,_) in enumerate(cases,1):
        command+=['-ss',str(sec),'-t','5','-i',str(clips[nm])]
        filters.append(f'[{j}:a]atrim=duration=5,asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,afade=in:d=0.07,afade=out:st=4.88:d=0.12[a{j}]')
    filters.append(''.join(f'[a{j}]' for j in range(1,len(cases)+1))+f'concat=n={len(cases)}:v=0:a=1[a]')
    out='compare.mp4' if cut is None else 'crop_compare.mp4'
    command+=['-filter_complex',';'.join(filters),'-map','0:v','-map','[a]','-c:a','aac','-b:a','160k','-c:v','h264_nvenc','-cq','17','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(directory/out)]
    p=subprocess.Popen(command,stdin=subprocess.PIPE)
    for nm,sec,title in cases:
        sl=slice(round(sec*30),round((sec+5)*30))
        wide=nm in ('legs','new');base=backdrop(title,wide,titles)
        cap=cv2.VideoCapture(str(clips[nm]));cap.set(1,sl.start)
        if cut is None:
            d=np.load(directory/f'{nm}_rot.npz')
            r=np.stack([d[k][sl] for k in modes]);valid=d['valid'][sl]
        else:
            d=np.load(directory/f'crop_{nm}_{int(sec-2.5)}.npz')
            r=np.stack([d[k][75:225] for k in modes]);valid=np.ones(150,bool)
        yy=yaw(r)
        a=np.stack([np.interp(np.arange(150),np.flatnonzero(valid),u[valid]) for u in yy])
        a=np.rad2deg(np.unwrap(np.deg2rad(a),axis=1));a-=360*np.round((a[:,:1]-a[0,0])/360)
        scale=60/max(np.ptp(a),30);yplot=318-(a-(a.max()+a.min())*.5)*scale
        xplot=np.linspace(16,441,150)
        for k in range(4):
            x=582+k%2*472;y=69+k//2*379
            for i,j in np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2):
                if j-i>=2:trace(base,np.c_[x+xplot[i:j],y+yplot[k,i:j]],colors[2],2)
        for i in range(150):
            ok,b=cap.read();assert ok
            img=base.copy()
            if wide:img[108:423,:560]=cv2.resize(b,(560,315),interpolation=cv2.INTER_AREA)
            else:img[69:805,75:490]=cv2.resize(b,(415,736),interpolation=cv2.INTER_AREA)
            if cut is not None:
                x0,y0,width,height=(0,108,560,315) if wide else (75,69,415,736)
                edge=y0+round(height*cut/100)
                shade=img[edge:y0+height,x0:x0+width];shade[:]=(shade*.36).astype('u1')
                line(img,(x0,edge),(x0+width,edge),teal,2)
                text(img,x0+10,edge+20,f'{cut}%   /   CROP',teal,.5)
            tick=sec+i/30
            text(img,430,33,f'{int(tick//60):02}:{tick%60:05.2f}',muted,.63)
            for k in range(4):
                x=582+k%2*472;y=69+k//2*379
                tile=img[y:y+365,x:x+457]
                line(tile,(xplot[i],281),(xplot[i],352),muted)
                if not valid[i]:
                    text(tile,228,154,'NO TRACK',muted,center=True);continue
                q=r[k,i]
                ang=[np.degrees(np.arctan2(q[1,0],q[1,1])),np.degrees(np.arcsin(np.clip(q[1,2],-1,1))),yy[k,i]]
                labels=axes(tile,np.array([227.,155.]),rotation(ang),84)
                for pos,s,t in labels:
                    text(tile,*pos,s,bg,.55,4,True);text(tile,*pos,s,t,.55,1,True)
                text(tile,355,28,f'{ang[2]:+.1f}',white,.63)
                cv2.circle(tile,(round(xplot[i]),round(yplot[k,i])),4,white,-1)
            p.stdin.write(memoryview(img))
        cap.release()
    p.stdin.close();assert p.wait()==0
if __name__=='__main__':render()
