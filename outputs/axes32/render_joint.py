from pathlib import Path
import numpy as np,sys,subprocess,cv2,json
H=Path(__file__).resolve().parent;O=H.parent;P=O.parent/'work/axes32'
sys.path.insert(0,str(O/'sixh'))
import ros as rr
from ros import Image,ImageDraw,font,col,white,muted,grid,bg,border,colors
cv2.setNumThreads(1)
H=H/'joint/real'
tags=['large','mix','joint']
pens=[col(s) for s in ['9db4ff','ffb765','50e2c5']]
def plain(im,x,y,s,c,sz=.59,w=1):
 cv2.putText(im,s,(int(x),int(y)),cv2.FONT_HERSHEY_DUPLEX,sz,c,w,cv2.LINE_AA)
def template(wide,n):
 canvas=np.full((960,1920,3),bg,np.uint8)
 for k in range(3):
  x=540+460*k
  roi=canvas[150:557,x+10:x+450]
  roi[:]=col('122237')
  for dim in [0,1]:
   for i in range(-24,25):
    a=np.array([220,202])+rr.P[:,dim]*32*i;v=rr.P[:,1-dim]*1300
    rr.line(roi,a-v,a+v,border if not i else grid)
  rr.dot(roi,[220,202],6,muted);rr.dot(roi,[220,202],3,bg)
  cv2.rectangle(canvas,(x+11,87),(x+15,135),pens[k],-1)
 for j in range(6):
  x=550+(j%3)*460;y=576+(j//3)*154
  cv2.rectangle(canvas,(x,y),(x+439,y+143),col('122237'),-1)
  for yy in (48,90,132):cv2.line(canvas,(x+17,y+yy),(x+423,y+yy),border if yy==90 else grid,1)
  for dx in range(0,407,58):cv2.line(canvas,(x+17+dx,y+48),(x+17+dx,y+132),grid,1)
 if wide:canvas[320:960,90:450]=128
 im=Image.fromarray(canvas);d=ImageDraw.Draw(im)
 def text(x,y,s,c=white,sz=20,bold=False):d.text((x,y),s,font=font(sz,bold),fill=c,anchor='lm')
 text(560,41,'髋部六轴对比',white,28,True)
 text(786,44,'固定视角   /   各轴归一化   /   30 秒回中',muted,18)
 for k,axis in enumerate(['X  前','Y  左','Z  上']):text(1260+94*k,42,axis,colors[k],19,True)
 for k,(title,note) in enumerate([('上轮扩容','原视觉编码器'),('混合训练','仅微调解码器'),('端到端','编码器与解码器联合微调')]):
  x=570+460*k
  text(x,110,title,pens[k],24,True);text(x+165,112,note,muted,17)
 for j,s in enumerate(['X  前后','Y  左右','Z  上下','侧倾 °','俯仰 °','偏航 °']):
  text(566+460*(j%3),599+(j//3)*154,s,colors[j%3],18,True)
 text(558,909,'同色曲线对应上方模型    ·    7 秒时间窗    ·    白线为当前帧    ·    角度折返处断线显示',muted,17)
 text(1580,909,'下半身出画  /  灰色为补边' if wide else '全身视频    /    30 fps',muted,17)
 if wide:
  text(12,302,'原片全幅 ↑     模型输入区域 ↓',muted,14)
 return np.array(im)
def draw(src,preview=False):
 name=src.stem;wide='BV1rRh' in name
 data=np.stack([np.loadtxt(H/f'{name}_{tag}.csv',delimiter=',',skiprows=1)[:,2:8] for tag in tags])
 n=data.shape[1];assert n in (2700,2550,8880)
 data[:,:,3:]=(data[:,:,3:]+180)%360-180
 limits=np.array([1,1,1,180,90,180])
 base=template(wide,n)
 origins=np.array([[770+460*k,352] for k in range(3)])
 pts=origins[:,None]+(data[:,:,:3]@rr.P.T)*64
 ydata=np.rint(-42*data/limits).astype(np.int32)
 gx=np.rint(np.linspace(0,406,211)).astype(np.int32)
 if preview:cap=cv2.VideoCapture(str(src))
 else:
  cap=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(src),'-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE)
  pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x960','-r','30','-i','-','-i',str(src),'-map','0:v:0','-map','1:a:0','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','19','-b:v','0','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart','-t',str(n/30),str(H/(name+'_compare.mp4'))],stdin=subprocess.PIPE)
 for i in ([758 if wide else 1467] if preview else range(n)):
  img=base.copy()
  if preview:
   cap.set(1,i);_,frame=cap.read()
  else:frame=np.frombuffer(cap.stdout.read(852*480*3),np.uint8).reshape((480,852,3) if wide else (852,480,3))
  if wide:
   img[:288,14:526]=cv2.resize(frame,(512,288),interpolation=cv2.INTER_AREA)
   img[320:800,90:450]=frame[:,246:606]
  else:img[:,:540]=cv2.resize(frame,(540,960))
  lo=max(0,min(i-105,n-211));j=i-lo
  for k in range(3):
   a=pts[k,i];color=pens[k]
   start=max(0,i-90)
   if i>0:rr.trace(img,pts[k,start:i+1],color,2)
   foot=origins[k]+rr.P[:,:2]@data[k,i,:2]*64
   rr.line(img,foot,a,muted);rr.dot(img,foot,4,color)
   labels=rr.axes(img,a,rr.rotation(data[k,i,3:]),103)
   for xy,letter,c in labels:
    plain(img,xy[0]-7,xy[1]+7,letter,bg,.68,5);plain(img,xy[0]-7,xy[1]+7,letter,c,.68,2)
  for h in range(6):
   x=567+(h%3)*460;y=576+(h//3)*154
   for k in range(3):
    v=data[k,i,h]
    plain(img,x+98+104*k,y+30,(f'{v:+.2f}' if h<3 else f'{v:+.1f}'),pens[k],.54)
    yy=ydata[k,lo:lo+211,h]
    curve=np.stack([gx+x,yy+y+90],axis=1)
    if h in (3,5) and np.ptp(yy)>42:
     pieces=np.split(curve,np.flatnonzero(abs(np.diff(yy))>42)+1)
    else:pieces=[curve]
    cv2.polylines(img,pieces,False,pens[k],2 if k==2 else 1,cv2.LINE_AA)
   cx=x+gx[j];cv2.line(img,(cx,y+46),(cx,y+134),white,1)
   for k in range(3):cv2.circle(img,(cx,y+90+int(ydata[k,i,h])),3,pens[k],-1,cv2.LINE_AA)
  plain(img,1590,52,f'{i//1800:02}:{i/30%60:05.2f} / {n//1800:02}:{n/30%60:02.0f}',white,.8)
  cv2.rectangle(img,(552,942),(1908,946),border,-1)
  cv2.rectangle(img,(552,942),(552+int(1356*i/(n-1)),946),pens[-1],-1)
  if preview:cv2.imwrite(str(P/(name+'.jpg')),cv2.resize(img,(1152,576),interpolation=cv2.INTER_AREA))
  else:
   pipe.stdin.write(img.tobytes())
   if i%1500==0:print(name,i,flush=True)
 if preview:cap.release()
 else:
  pipe.stdin.close();cap.stdout.close();assert cap.wait()==0 and pipe.wait()==0
if __name__=='__main__':
 for src in sorted(O.glob('BV*.mp4')):draw(src,'preview' in sys.argv)
