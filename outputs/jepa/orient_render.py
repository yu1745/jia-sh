from pathlib import Path
import cv2,numpy as np,subprocess,sys,time,json
J=Path(__file__).resolve().parent
R=J/'orient/real_C'
sys.path.insert(0,str(J.parent/'sixh'))
import ros as rr
from ros import Image,ImageDraw,font,col,white,muted,grid,bg,border,colors,teal,line,dot
cv2.setNumThreads(1)
W,H=1440,852
center=np.array([797,319]);circle=np.array([1244,319]);panel=col('112136')
def plain(im,x,y,s,c=white,sz=.64,w=1,centered=False):
 if centered:x-=cv2.getTextSize(s,cv2.FONT_HERSHEY_DUPLEX,sz,w)[0][0]/2
 cv2.putText(im,s,(int(x),int(y)),cv2.FONT_HERSHEY_DUPLEX,sz,c,w,cv2.LINE_AA)
def template(wide,index,n):
 im=np.full((H,W,3),bg,np.uint8)
 im[94:544,502:1090]=panel
 roi=im[94:544,502:1090]
 for dim in [0,1]:
  for i in range(-25,26):
   a=center-[502,94]+rr.P[:,dim]*49*i;v=rr.P[:,1-dim]*1300
   line(roi,a-v,a+v,col('355066') if i==0 else grid)
 for k in range(3):
  v=rr.P[:,k]*170
  for i in np.arange(0,1,.065):line(im,center+i*v,center+(i+.032)*v,col('75899f'),2)
  dot(im,center+v,4,col('75899f'))
 im[94:544,1103:1418]=panel
 for rad in (59,116):cv2.circle(im,tuple(circle),rad,border,1,cv2.LINE_AA)
 for d in np.arange(0,360,10):
  a=np.deg2rad(d);u=np.array([np.sin(a),np.cos(a)])
  line(im,circle+u*(0 if d%90==0 else 109),circle+u*116,muted if d%90 else col('46617b'),2 if not d%30 else 1)
 for k in range(3):
  x=502+309*k
  im[564:767,x:x+298]=panel
  for t in range(9):line(im,[x+17+33*t,623],[x+17+33*t,744],grid)
  for dy in (-60,0,60):line(im,[x+17,684+dy],[x+281,684+dy],border if not dy else col('566e88'))
  line(im,[x+2,565],[x+84,565],colors[k],3)
 if wide:im[303:837,90:390]=128
 canvas=Image.fromarray(im);d=ImageDraw.Draw(canvas)
 def txt(x,y,s,c=white,sz=19,bold=False,anchor='lm'):d.text((x,y),s,font=font(sz,bold),fill=c,anchor=anchor)
 txt(503,43,'髋部朝向',white,28,True)
 txt(664,45,'V-JEPA 2.1    /    C203    ·    交叉注意力',teal,19,True)
 txt(521,119,'ROS   /   固定原点',white,18,True)
 for j,s in enumerate(['X  前','Y  左','Z  上']):txt(845+j*79,119,s,colors[j],18,True)
 txt(1119,119,'俯视偏航',white,18,True)
 txt(1244,177,'背向',muted,17,False,'mm')
 txt(1244,462,'面向镜头',muted,17,False,'mm')
 txt(1116,319,'−',muted,16)
 txt(1373,319,'+',muted,16)
 txt(525,519,'虚线为零度参考方向',muted,15)
 for k,s in enumerate(['侧倾  Roll','俯仰  Pitch','偏航  Yaw']):
  x=502+k*309;txt(x+16,591,s,colors[k],20,True)
  txt(x+275,592,'°',colors[k],22,True)
 txt(506,800,'8 秒时间窗    ·    白线为当前帧    ·    ±180° 处断线',muted,17)
 txt(1415,800,['01   /   全身','02   /   全身','03   /   黑裙及腿部遮挡'][index],white,18,True,'rm')
 if wide:
  txt(14,285,'上方原片全幅   /   下方模型输入，灰色为补边',muted,16)
 return np.array(canvas)
def stamp(t):return f'{int(t//60):02}:{t%60:05.2f}'
def render(src,index,preview=False):
 name=src.stem;wide=index==2
 with np.load(R/(name+'.npz')) as file:
  ang=file['angles'];assert file['seed']==203
 n=len(ang);base=template(wide,index,n)
 assert n==[2700,2550,8880][index]
 gx=np.rint(np.linspace(0,264,241)).astype(np.int32)
 amp=np.array([180,90,180]);yy=np.rint(-60*ang/amp).astype(np.int32)
 vf='-fps_mode passthrough -pix_fmt bgr24 -f rawvideo -'.split()
 cap=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(src),*vf],stdout=subprocess.PIPE)
 out=R/(name+'_C.mp4')
 if not preview:
  pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-i',str(src),'-map','0:v:0','-map','1:a:0','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','19','-b:v','0','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart','-t',str(n/30),str(out)],stdin=subprocess.PIPE)
 started=time.time()
 for i in range(n):
  frame=np.frombuffer(cap.stdout.read(852*480*3),np.uint8).reshape((480,852,3) if wide else (852,480,3))
  if preview and i!=[1467,1661,711][index]:continue
  img=base.copy()
  if wide:
   img[:270,:480]=cv2.resize(frame,(480,270),interpolation=cv2.INTER_AREA)
   img[303:703,90:390]=cv2.resize(frame[:,246:606],(300,400),interpolation=cv2.INTER_AREA)
  else:img[:,:480]=frame
  plain(img,1267,54,stamp(i/30)+' / '+stamp(n/30),white,.75,1,True)
  labels=rr.axes(img,center,rr.rotation(ang[i]),174)
  for pt,letter,c in labels:
   plain(img,pt[0],pt[1]+9,letter,bg,.84,6,True);plain(img,pt[0],pt[1]+9,letter,c,.84,2,True)
  theta=np.deg2rad(ang[i,2]);u=np.array([np.sin(theta),np.cos(theta)])
  v=np.array([-u[1],u[0]])
  q=np.stack([circle+u*105,circle+u*56+v*20,circle+u*66,circle+u*56-v*20])
  line(img,circle,circle+u*77,colors[0],7)
  cv2.fillPoly(img,[np.rint(q).astype(np.int32)],colors[0],cv2.LINE_AA)
  dot(img,circle,8,white);dot(img,circle,4,bg)
  plain(img,1244,516,f'{ang[i,2]:+.1f} deg',colors[2],.70,1,True)
  lo=max(0,min(i-120,n-241));j=i-lo
  for k in range(3):
   x=502+309*k
   plain(img,x+220,601,f'{ang[i,k]:+.1f}',white,.8,1,True)
   lineY=yy[lo:lo+241,k]
   curve=np.stack([gx+x+17,lineY+684],1)
   for segment in np.split(curve,np.flatnonzero(abs(np.diff(ang[lo:lo+241,k]))>180)+1):
    if len(segment)>1:cv2.polylines(img,[segment],False,colors[k],2,cv2.LINE_AA)
   cx=x+17+gx[j];line(img,[cx,622],[cx,746],white)
   dot(img,[cx,684+lineY[j]],5,colors[k]);dot(img,[cx,684+lineY[j]],2,white)
  line(img,[504,830],[1417,830],border,4);line(img,[504,830],[504+913*i/(n-1),830],teal,4)
  if i==[1467,1661,711][index]:cv2.imwrite(str(R/(name+'.jpg')),img,[cv2.IMWRITE_JPEG_QUALITY,94])
  if preview:break
  pipe.stdin.write(img.tobytes())
  if i%1500==0:print(name,i,round(time.time()-started,1),flush=True)
 if preview:cap.terminate();cap.stdout.close();cap.wait();return
 pipe.stdin.close();cap.stdout.close()
 assert cap.wait()==0 and pipe.wait()==0
 print('done',name,n,round(time.time()-started,1),flush=True)
if __name__=='__main__':
 for i,src in enumerate(sorted(J.parent.glob('BV*.mp4'))):
  f=R/(src.stem+'.npz')
  if 'preview' in sys.argv and not f.exists():continue
  while not f.exists():time.sleep(2)
  if 'preview' not in sys.argv:time.sleep(1)
  render(src,i,'preview' in sys.argv)

