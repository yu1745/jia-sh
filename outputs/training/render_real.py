"""Side-by-side 30Hz video and a fixed, right-handed ROS plot."""
from pathlib import Path
import cv2,numpy as np,sys,subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
root=Path(__file__).resolve().parents[2]
o=root/'outputs';w=root/'work'
sys.path.insert(0,str(o))
from vmd6 import displacement
cv2.setNumThreads(2)
prefix='real85' if '0735' in sys.argv else 'real90'
src=o/('BV1FyHX6zEUN_0735-0900.mp4' if prefix=='real85' else 'BV1FyHX6zEUN_0330-0500.mp4')
if 'fullbody' in sys.argv:prefix=prefix.replace('real','full')
W,H=920,852
def col(s):return tuple(bytes.fromhex(s)[::-1])
white=col('f0f6ff');muted=col('a4b8ce');teal=col('6de1d6')
colors=[col(s) for s in ('ff625e','55e496','579cff')]
grid=col('21354a');border=col('31465c');bg=col('0d1828')
@lru_cache(None)
def font(size,bold=False,mono=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+(('consolab.ttf' if bold else 'consola.ttf') if mono else ('msyhbd.ttc' if bold else 'msyh.ttc')),size)
def line(img,p,q,c,width=1):cv2.line(img,tuple(np.rint(p).astype(int)),tuple(np.rint(q).astype(int)),c,width,cv2.LINE_AA)
def dot(img,p,r,c):cv2.circle(img,tuple(np.rint(p).astype(int)),r,c,-1,cv2.LINE_AA)
def trace(img,points,c,width=2):cv2.polylines(img,[np.rint(points).astype(np.int32)],False,c,width,cv2.LINE_AA)
az=.68;el=.49
P=np.array([[np.sin(az),np.cos(az),0],[np.sin(el)*np.cos(az),-np.sin(el)*np.sin(az),-np.cos(el)]])
view=np.cross(P[1],P[0])
def rotation(v):
    r,p,y=np.radians(v);C=np.cos;S=np.sin
    return np.array([[C(y)*C(p),S(y)*C(p),-S(p)],[C(y)*S(p)*S(r)-S(y)*C(r),S(y)*S(p)*S(r)+C(y)*C(r),C(p)*S(r)],[C(y)*S(p)*C(r)+S(y)*S(r),S(y)*S(p)*C(r)-C(y)*S(r),C(p)*C(r)]])
def axes(img,center,R,length):
    labels=[]
    for k in np.argsort(R@view):
        d=P@R[k];end=center+length*d
        norm=max(np.linalg.norm(d),.001)
        u=d/norm;n=np.array([-u[1],u[0]])
        c=colors[k];base=end-24*d
        shade=tuple(int(x*.65) for x in c)
        line(img,center,base,shade,10)
        line(img,center-n,base-n,c,7)
        line(img,center-n*2,base-n*2,tuple(int(x*.65+255*.35) for x in c),2)
        for side,cc in ((1,shade),(-1,c)):
            cv2.fillConvexPoly(img,np.rint([end,base+n*side*11,base]).astype(np.int32),cc,cv2.LINE_AA)
        labels.append((end+u*18,'XYZ'[k],c))
    dot(img,center,9,white);dot(img,center,5,bg)
    return labels
def setup(data,normalized):
    xyz=data[:,:3]
    extent=np.ptp(xyz@P.T,axis=0)
    scale=min(510/max(extent[0],.1),173/max(extent[1],.1),115 if normalized else 62)
    xy=xyz@P.T*scale
    origin=np.array([454,310])-(xy.min(0)+xy.max(0))/2
    pts=xy+origin
    base=np.full((H,W,3),bg,np.uint8)
    step=.25 if normalized else 1
    while scale*step<30:step*=2
    g=base[82:537]
    # XY plane, Z=0
    for axis in (0,1):
        for j in range(-65,66):
            a=origin-[0,82]+P[:,axis]*step*j*scale
            v=P[:,1-axis]*2200
            line(g,a-v,a+v,border if not j else grid if j%5==0 else col('192c40'))
    dot(base,origin,6,muted);dot(base,origin,3,bg)
    line(base,[26,539],[894,539],border)
    for k in range(6):
        x=25+k%3*295;y=554+k//3*113
        cv2.rectangle(base,(x,y),(x+279,y+99),col('14263a'),-1)
        line(base,[x,y+1],[x+279,y+1],border)
        line(base,[x,y+1],[x+56,y+1],colors[k%3],2)
    im=Image.fromarray(base);d=ImageDraw.Draw(im)
    def draw(x,y,s,c,size,b=False):d.text((x,y),s,font=font(size,b),fill=c,anchor='lm')
    draw(27,39,'ROS   /   髋部六轴',white,28,True)
    draw(305,41,'归一化  ·  30 秒回中' if normalized else '首帧相对位移  ·  MMD',muted,17)
    for k,s in enumerate(['X  前','Y  左','Z  上']):draw(665+79*k,41,s,colors[k],18,True)
    draw(26,107,'固定世界坐标系',muted,16)
    draw(26,135,'每格 '+str(step)+(' 归一化单位' if normalized else ' MMD'),muted,15)
    draw(742,107,'最近 3 秒轨迹',teal,16)
    for k,s in enumerate(['X  前后','Y  左右','Z  上下','Roll  侧倾','Pitch  俯仰','Yaw  偏航']):
        draw(40+k%3*295,581+k//3*113,s,colors[k%3],18,True)
    draw(27,815,'RTMPose  +  DINOv2',white,17,True)
    draw(236,815,'全身 · 转身优化' if prefix.startswith('full') else '时序参考帧',muted,16)
    base=np.array(im)
    # Continuous unwrapped angle traces, 6-second window with time cursor.
    return base,pts,origin,scale
def render(data,normalized,preview=False):
    base,pts,origin,scale=setup(data,normalized)
    count=len(data)
    if not preview:
        name=prefix+'_ros'+('_return' if normalized else '')
        pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','920x852','-r','30','-i','-','-i',str(src),'-filter_complex','[0:v]format=yuv420p[r];[1:v][r]hstack=inputs=2[v]','-map','[v]','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(o/(name+'.mp4'))],stdin=subprocess.PIPE)
    else:
        cap=cv2.VideoCapture(str(src))
    for i in ([0,330,701] if preview else range(count)):
        img=base.copy()
        p=pts[i];foot=origin+P[:,:2]@data[i,:2]*scale
        line(img,foot,p,muted,1);dot(img,foot,4,muted)
        for j in range(6):
            a=max(0,i-90+15*j);b=max(0,i-75+15*j)
            if b>a:trace(img,pts[a:b+1],tuple(int(x*(.25+.15*j)) for x in teal),2)
        labels=axes(img,p,rotation(data[i,3:]),117)
        start=max(0,min(i-90,count-181));end=start+181
        for k in range(6):
            vals=data[start:end,k]
            x=40+k%3*295;y=603+k//3*113
            lo,hi=vals.min(),vals.max()
            span=max(hi-lo, (.25 if normalized else .8) if k<3 else 15)
            yy=y+20-36*(vals-(hi+lo)/2)/span
            xx=np.linspace(x,x+248,len(vals))
            line(img,[x,y+20],[x+248,y+20],border)
            j=i-start
            trace(img,np.c_[xx,yy],colors[k%3])
            line(img,[xx[j],y-2],[xx[j],y+42],muted)
            dot(img,(xx[j],yy[j]),4,white)
        line(img,[376,815],[696,815],border,4);line(img,[376,815],[376+320*i/(count-1),815],teal,4)
        im=Image.fromarray(img);d=ImageDraw.Draw(im)
        for pos,s,c in labels:
            d.text(tuple(pos),s,font=font(22,True,True),fill=c,anchor='mm',stroke_width=3,stroke_fill=bg)
        for k,v in enumerate(data[i]):
            text=f'{v:+.2f}' if k<3 else f'{v:+.1f}°'
            d.text((290+k%3*295,582+k//3*113),text,font=font(24,True,True),fill=white,anchor='rm')
        d.text((894,815),f'{i//1800:02}:{i/30%60:05.2f} / {count//1800:02}:{count//30%60:02}',font=font(19,True,True),fill=white,anchor='rm')
        if preview:
            cap.set(1,i);_,frame=cap.read()
            cv2.imwrite(str(w/f'ros_{i}.jpg'),np.hstack([frame,np.asarray(im)]))
        else:
            pipe.stdin.write(im.tobytes())
            if i%600==0:print(name,i,flush=True)
    if not preview:
        pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':
    a=np.loadtxt(o/(prefix+'.csv'),delimiter=',',skiprows=1)
    assert a.shape==(2550 if prefix.endswith('85') else 2700,11) and np.isfinite(a).all()
    xyz=a[:,2:5]
    norm=displacement(xyz)
    np.savetxt(o/(prefix+'_normalized.csv'),np.c_[a[:,:2],norm['position_norm'],norm['position_return'],a[:,5:8]],header='frame,time_s,x_norm,y_norm,z_norm,x_return,y_return,z_return,roll_deg,pitch_deg,yaw_deg',delimiter=',',fmt='%.7f',comments='')
    normalized='return' in sys.argv
    data=np.c_[norm['position_return'] if normalized else xyz,a[:,5:8]]
    render(data,normalized,'preview' in sys.argv)


