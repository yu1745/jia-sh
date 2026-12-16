"""Compare paired video predictions and metric depth changes over 5 s."""
from recover_real import R,clips,cases,choice,cv2,np
from preview import axes,rotation,Image,ImageDraw,font,col,white,teal,muted,colors,line,trace,bg,text,subprocess,yaw

def build():
    dep=min('HI',key=lambda m:choice(m)[1]);rot=min('JK',key=lambda m:choice(m)[1])
    print('dev choice',dep,rot)
    amber=col('ffba6b')
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1536x840','-r','30','-i','-']
    filters=[]
    for j,(nm,sec,_,_) in enumerate(cases,1):
        cmd+=['-ss',str(sec+2.5),'-t','5','-i',str(clips[nm])]
        filters.append(f'[{j}:a]atrim=duration=5,asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,afade=in:d=0.07,afade=out:st=4.88:d=0.12[a{j}]')
    filters.append(''.join(f'[a{j}]' for j in range(1,len(cases)+1))+f'concat=n={len(cases)}:v=0:a=1[a]')
    cmd+=['-filter_complex',';'.join(filters),'-map','0:v','-map','[a]','-c:a','aac','-b:a','160k','-c:v','h264_nvenc','-cq','17','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(R/'compare.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for case,(nm,sec,_,_) in enumerate(cases):
        d=np.load(R/f'{nm}_{sec}.npz');s=slice(75,225)
        r=np.stack([d[f'{m}_r{k}'][s] for k in (100,60) for m in ['E',rot]])
        z=-np.stack([d[f'{m}_z{k}'][s] for m in ['E',dep] for k in (100,60)])*100
        z-=z[:,0:1]
        peak=max(20,np.ceil(abs(z).max()/10)*10)
        img=Image.new('RGB',(1536,840),bg);q=ImageDraw.Draw(img)
        def label(x,y,t,c=white,n=21):q.text((x,y),t,font=font(n,True),fill=c,anchor='lm')
        label(22,33,['转身  01','转身  02','低姿态','侧身转向'][case],white,24)
        label(579,33,'原版 E',white,24);label(1050,33,f'新分支    朝向 {rot}   /   深度 {dep}',white,24)
        for i in range(4):
            x=573+i%2*475;y=66+i//2*257
            q.rounded_rectangle((x,y,x+456,y+242),radius=10,fill=col('132639'))
            label(x+16,y+25,'完整画面' if i<2 else '保留上方 60%',teal if i<2 else amber,18)
            label(x+306,y+25,'偏航',muted,17)
            for f in range(-10,11):
                for u in (-1,1):
                    pts=[(x+j,y+137+f*15+u*.36*(j-226)) for j in range(10,448,5) if 49<137+f*15+u*.36*(j-226)<232]
                    if len(pts)>1:q.line(pts,fill=col('20384d'))
        for k in range(2):
            x=573+k*475
            q.rounded_rectangle((x,581,x+456,820),radius=10,fill=col('132639'))
            label(x+14,608,'前后位移   /   厘米',white,18)
            label(x+234,608,'完整',teal,17);label(x+357,608,'裁切',amber,17)
            for y,st in [(647,f'+{peak:.0f}'),(722,'0'),(797,f'−{peak:.0f}')]:
                label(x+7,y,st,muted,14);q.line((x+50,y,x+440,y),fill=col('2b435a'))
        if nm=='new':
            label(23,495,'暗区只在裁切输入中移除',amber,20)
            label(23,554,'曲线使用相同刻度，向上表示靠近镜头。',muted,18)
            label(23,602,'各段位移从零开始。真人画面无逐帧真值。',muted,18)
        base=np.array(img)
        for k in range(4):
            x=573+k//2*475
            trace(base,np.c_[x+np.linspace(50,440,150),722-75*z[k]/peak],[teal,amber][k%2],2)
        cap=cv2.VideoCapture(str(clips[nm]));cap.set(1,sec*30+75)
        for i in range(150):
            ok,b=cap.read();assert ok
            a=base.copy()
            x,y,w,h=(0,110,550,310) if nm=='new' else (56,66,424,754)
            a[y:y+h,x:x+w]=cv2.resize(b,(w,h),interpolation=cv2.INTER_AREA)
            cut=y+round(h*.6)
            a[cut:y+h,x:x+w]=(a[cut:y+h,x:x+w]*.48).astype('u1')
            line(a,(x,cut),(x+w,cut),amber,2)
            text(a,x+8,cut+17,'60%   /   CROP',amber,.5)
            ts=sec+2.5+i/30
            text(a,383,33,f'{int(ts//60):02}:{ts%60:05.2f}',muted,.65)
            for k in range(4):
                x=573+k%2*475;y=66+k//2*257
                v=r[k,i]
                ang=[np.degrees(np.arctan2(v[1,0],v[1,1])),np.degrees(np.arcsin(np.clip(v[1,2],-1,1))),yaw(v)]
                for pos,letter,color in axes(a,np.array([x+228.,y+138.]),rotation(ang),75):
                    text(a,*pos,letter,bg,.55,4,True);text(a,*pos,letter,color,.55,1,True)
                text(a,x+352,y+25,f'{ang[2]:+.1f}',white,.59)
            for k in range(2):
                x=573+k*475
                cursor=round(x+50+390*i/149)
                line(a,(cursor,639),(cursor,802),muted)
                for l,c in enumerate([teal,amber]):
                    val=z[2*k+l,i]
                    text(a,x+278+l*123,608,f'{val:+.1f}',white,.52)
                    cv2.circle(a,(cursor,round(722-75*val/peak)),4,c,-1)
            p.stdin.write(memoryview(a))
        cap.release()
    p.stdin.close();assert p.wait()==0
if __name__=='__main__':build()
