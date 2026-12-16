"""One source and two equal-size ROS views. Both traces share a scale and a clock."""
import sys,subprocess,time
import numpy as np, cv2
from PIL import Image,ImageDraw
from pathlib import Path
H=Path(__file__).resolve().parent
B=H.parent/'semantic_proto'
W=H.parents[1]/'work'
O=H/'six_compare'
sys.path.insert(0,str(B))
from render import ros,col,ink,low,bg,panel,grid,mint,gold,label,inks
ros.white=ink;ros.bg=bg
clips={
 'first':(B.parent/'BV1FyHX6zEUN_0330-0500.mp4','','第一段   /   03:30 – 05:00',48.9),
 'second':(B.parent/'BV1FyHX6zEUN_0735-0900.mp4','','第二段   /   07:35 – 09:00',55.3),
 'occlusion':(B.parent/'BV1rRhGekE4N.mp4','crop=360:480:246:0,pad=360:640:0:0:color=0x808080,','第三段   /   下半身出画',20.),
 'wide':(W/'dino_new30.mp4','crop=594:864:471:0,pad=594:1056:0:96:color=0x808080,','第四段   /   横屏中心裁剪',38.)}
def plate(title):
    rgb=np.full((900,1600,3),bg,np.uint8)
    for x,c in [(531,gold),(1066,mint)]:
        rgb[80:553,x:x+511]=panel
        rgb[80:84,x:x+511]=c
        for dim in [0,1]:
            for i in range(-5,6):
                a=np.array([x+255,394])+ros.P[:,dim]*i*29
                d=ros.P[:,1-dim]*145
                ros.line(rgb,a-d,a+d,grid,1)
        ros.dot(rgb,[x+255,326],4,low)
    rgb[574:855,531:1577]=panel
    im=Image.fromarray(rgb)
    d=ImageDraw.Draw(im)
    def text(x,y,s,color=ink,size=19,bold=False):d.text((x,y),s,font=ros.font(size,bold),fill=color,anchor='lm')
    text(532,39,'六轴输出对比',ink,28,True)
    text(762,41,title,low,18)
    text(553,117,'冻结版',gold,23,True)
    text(656,118,'Semantic v2',low,17)
    text(1088,117,'新模型',mint,23,True)
    text(1192,118,'配对动捕监督   /   空间 PCA',low,17)
    text(552,598,'六轴',low,15)
    text(659,598,'冻结版',gold,15,True)
    text(770,598,'新模型',mint,15,True)
    text(865,598,'同步曲线   /   8 秒',low,15)
    text(1250,598,'偏航曲线按 ±180° 分段显示',low,15)
    text(533,878,'X 前     Y 左     Z 上        位移为归一化幅度，旋转单位为度',low,16)
    text(1377,878,'无真人六轴真值',low,16)
    rgb=np.array(im)
    for j,k in enumerate(['X','Y','Z','Roll','Pitch','Yaw']):
        y=634+39*j
        label(rgb,k,552,y+6,inks[j],.61)
        ros.line(rgb,[866,y],[1551,y],grid,1)
    return rgb
def series(a,center):
    positions=np.array([center,326])+a[:,:3]@ros.P.T*83
    v=a.copy()
    v[:,5]=(v[:,5]+180)%360-180
    scale=np.array([1.,1.,1.,48.,85.,180.])
    yy=np.rint(634+np.arange(6)*39-np.clip(v/scale,-1.,1.)*17).astype(np.int32)
    return a,positions,v,yy
xx=np.rint(np.linspace(866,1551,240)).astype('i')
def draw(temp,curves,i,video):
    pic=temp.copy()
    pic[:,:506]=video
    label(pic,'%02d:%02d.%02d'%(i//1800,(i//30)%60,(i%30)*100//30),1428,48,ink,.81)
    lo=max(0,min(i-120,len(curves[0][0])-240))
    pts=np.empty((240,2),'i')
    pts[:,0]=xx
    for m,(a,pos,v,y) in enumerate(curves):
        tint=(gold,mint)[m]
        ros.trace(pic,pos[max(0,i-24):i+1],tint,2)
        for p,s,c in ros.axes(pic,pos[i],ros.rotation(a[i,3:]),122):
            label(pic,s,p[0],p[1]+6,c,.7,True)
        for j in range(6):
            row=634+39*j
            label(pic,('%+.2f' if j<3 else '%+.1f')%v[i,j],682+111*m,row+6,tint,.58,True)
            pts[:,1]=y[lo:lo+240,j]
            segments=[pts]
            if j==5:
                split=np.flatnonzero(abs(np.diff(v[lo:lo+240,5]))>180)+1
                if len(split):segments=np.split(pts,split)
            cv2.polylines(pic,segments,False,tint,2 if not m else 1,cv2.LINE_AA)
    cx=int(xx[i-lo])
    ros.line(pic,[cx,615],[cx,848],ink,1)
    for m,(_,_,_,y) in enumerate(curves):
        for j in range(6):ros.dot(pic,[cx,y[i,j]],3,(gold,mint)[m])
    return pic
def render(name,preview=False):
    file,flt,title,moment=clips[name]
    a=np.load(B/f'real/{name}.npz')['axes']
    b=np.load(O/f'{name}.npz')['axes']
    assert a.shape==b.shape and np.isfinite(b).all()
    curves=[series(a,786),series(b,1321)]
    template=plate(title)
    dest=O/(name+'.mp4')
    part=O/(name+'.partial.mp4')
    n=len(a)
    k=round(moment*30)
    cmd=['ffmpeg','-nostdin','-loglevel','error']
    vf=flt+'scale=506:900:flags=lanczos'
    if preview:
        data=subprocess.check_output(cmd+['-ss',str(moment),'-i',str(file),'-vf',vf,'-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'])
        img=draw(template,curves,k,np.frombuffer(data,'u1').reshape(900,506,3))
        cv2.imwrite(str(O/(name+'.jpg')),img[:,:,::-1])
        return
    if dest.exists():raise FileExistsError(dest)
    reader=subprocess.Popen(cmd+['-i',str(file),'-an','-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
    enc=subprocess.Popen(cmd+['-y','-f','rawvideo','-s','1600x900','-r','30','-pix_fmt','rgb24','-i','-','-i',str(file),'-map','0:v:0','-map','1:a:0',
      '-af','atrim=duration=%.8f'%(n/30),
      '-c:a','aac','-b:a','160k','-c:v','h264_nvenc','-preset','p4','-g','60','-rc','vbr','-cq','18','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(part)],stdin=subprocess.PIPE)
    t=time.time()
    try:
        for i in range(n):
            data=reader.stdout.read(506*900*3)
            img=draw(template,curves,i,np.frombuffer(data,'u1').reshape(900,506,3))
            if i==k:cv2.imwrite(str(O/(name+'.jpg')),img[:,:,::-1])
            enc.stdin.write(img.tobytes())
            if i%1500==1499:print(name,i+1,n,round(time.time()-t,1),flush=True)
        assert not reader.stdout.read(1)
        enc.stdin.close()
        assert reader.wait()==0 and enc.wait()==0
        part.rename(dest)
        print('finished',name,n,round(time.time()-t,1),flush=True)
    finally:
        if reader.poll() is None:reader.terminate()
        if enc.poll() is None:enc.terminate()
if __name__=='__main__':
    args=[s for s in sys.argv[1:] if s!='preview']
    for src in args or clips:render(src,'preview' in sys.argv)
