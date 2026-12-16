from render_real import *
import render_real as rr
src=o/'BV1rRhGekE4N.mp4'
a=np.load(w/'legresults.npz')
seg,valid,conf,q,anchor=[a[k] for k in ('seg','valid','conf','q','anchor')]
n=len(seg)
normalized='return' in sys.argv
data=a['norm' if normalized else 'dof']
name='legs_ros'+('_return' if normalized else '')
palette=[teal,col('91b8ff'),col('ffba64'),col('f88ba6')]
@lru_cache(1024)
def sprite(s,size,c,bold=True):
    f=font(size,bold,True)
    im=Image.new('L',(max(1,int(f.getlength(s)+5)),size+8))
    ImageDraw.Draw(im).text((2,size//2+4),s,font=f,anchor='lm',fill=255)
    m=np.asarray(im,dtype=np.float32)[:,:,None]/255
    return m,m*np.float32(c)
def num(img,x,y,s,c=white,size=22):
    m,u=sprite(s,size,c)
    h,l=m.shape[:2];roi=img[y-h//2:y-h//2+h,x-l:x]
    roi[:]=roi*(1-m)+u
def static():
    im=Image.new('RGB',(852,372),bg)
    d=ImageDraw.Draw(im)
    def tx(x,y,s,c=white,size=18,b=False):
        d.text((x,y),s,font=font(size,b),anchor='lm',fill=c)
    tx(32,44,'关节识别得分',white,25,True)
    tx(244,46,'左右两侧平均值',muted,17)
    tx(680,46,'最近 6 秒',muted,17)
    for k,label in enumerate(['肩部','髋部','膝盖','脚踝']):
        y=105+k*57
        tx(34,y,label,palette[k],20,True)
        d.rounded_rectangle((123,y-6,434,y+6),6,fill=border)
    tx(34,334,'参考帧质量',muted)
    tx(350,334,'当前片段',muted)
    tx(588,334,'有效参考帧',muted)
    d.line((27,302,823,302),fill=border,width=1)
    return np.asarray(im)
def gap():
    im=Image.new('RGB',(920,852),bg)
    d=ImageDraw.Draw(im)
    d.text((460,388),'未检测到可用人体',font=font(30,True),anchor='mm',fill=white)
    d.text((460,447),'暂停六轴输出',font=font(22),anchor='mm',fill=muted)
    return np.asarray(im)
panel=static();empty=gap()
def left(i):
    img=panel.copy()
    if not valid[i]:return img
    for k,v in enumerate(conf[i]):
        y=105+57*k
        line(img,(124,y),(124+308*np.clip(v,0,1),y),palette[k],10)
        num(img,527,y,f'{v:.2f}',palette[k],23)
        b=max(0,i-179);vals=conf[b:i+1,k]
        idx=np.flatnonzero(~np.isfinite(vals))
        if len(idx):vals=vals[idx[-1]+1:]
        x=np.linspace(808-1.42*(len(vals)-1),808,len(vals))
        line(img,[552,y+18],[808,y+18],border)
        trace(img,np.c_[x,y+18-36*vals],palette[k],2)
        dot(img,[808,y+18-36*v],3,white)
    num(img,244,335,f'{q[i]:.2f}',teal)
    num(img,509,335,str(seg[i]))
    num(img,805,335,str(acount[seg[i]]),teal)
    return img
acount=np.bincount(seg,weights=anchor).astype(int)
def right(i):
    if not valid[i]:
        img=empty.copy()
    else:
        img=base.copy()
        p=pts[i-first];foot=origin+P[:,:2]@data[i,:2]*scale
        line(img,foot,p,muted,1);dot(img,foot,4,muted)
        for j in range(6):
            begin=max(first,i-90+15*j);end=max(first,i-75+15*j)
            if end>begin:trace(img,pts[begin-first:end-first+1],tuple(int(x*(.25+.15*j)) for x in teal),2)
        labels=axes(img,p,rotation(data[i,3:]),117)
        for pos,s,c in labels:num(img,int(pos[0])+9,int(pos[1]),s,c,22)
        start=max(first,min(i-90,last-181));end=min(last,start+181)
        xx=np.linspace(0,248,end-start)
        for k in range(6):
            vals=data[start:end,k]
            x=40+k%3*295;y=603+k//3*113
            lo,hi=vals.min(),vals.max()
            span=max(hi-lo,(.25 if normalized else .8) if k<3 else 15)
            yy=y+20-36*(vals-(hi+lo)/2)/span
            line(img,[x,y+20],[x+248,y+20],border)
            j=i-start
            trace(img,np.c_[xx+x,yy],colors[k%3])
            line(img,[x+xx[j],y-2],[x+xx[j],y+42],muted)
            dot(img,(x+xx[j],yy[j]),4,white)
            v=data[i,k]
            num(img,290+k%3*295,582+k//3*113,f'{v:+.2f}' if k<3 else f'{v:+.1f}°',white,24)
    line(img,[376,815],[696,815],border,4);line(img,[376,815],[376+320*i/(n-1),815],teal,4)
    num(img,894,815,f'{i//1800:02}:{i/30%60:05.2f} / 04:56',white,19)
    return img
preview='preview' in sys.argv
if not preview:
    # Pack left footer below the right graph. FFmpeg restores the original source above it.
    pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','fatal','-f','rawvideo','-pix_fmt','bgr24','-s','920x1224','-r','30','-i','-','-i',str(src),'-filter_complex','[0:v]format=yuv420p,split[r][b];[r]crop=920:852:0:0[right];[b]crop=852:372:0:852[bottom];[1:v]settb=1/30,setpts=N[top];[top][bottom]vstack=shortest=1[left];[left][right]hstack=shortest=1[v]','-map','[v]','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-t','296','-movflags','+faststart',str(o/(name+'.mp4'))],stdin=subprocess.PIPE)
else:cap=cv2.VideoCapture(str(src))
buf=np.zeros((1224,920,3),np.uint8)
curr=0
for i in ([660,4880,7170] if preview else range(n)):
    if valid[i] and seg[i]!=curr:
        curr=seg[i];inds=np.flatnonzero(seg==curr)
        first,last=inds[0],inds[-1]+1
        base,pts,origin,scale=setup(data[first:last],normalized)
    buf[:852]=right(i)
    buf[852:,:852]=left(i)
    if preview:
        cap.set(1,i);_,frame=cap.read()
        out=np.hstack([np.vstack([frame,buf[852:,:852]]),buf[:852]])
        cv2.imwrite(str(w/f'legcheck{i}.jpg'),cv2.resize(out,(1063,511)))
    else:
        pipe.stdin.write(memoryview(buf))
        if i%900==0:print(name,i,flush=True)
if not preview:
    pipe.stdin.close();assert pipe.wait()==0

