from audit_metrics import *
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
import cv2,subprocess
cv2.setNumThreads(2)
cases=[(10366,0,'转身幅度偏小'),(10366,1,'换装后，两个模型的转向分歧'),(10366,2,'额外转圈，末段背向误判'),(10437,0,'开头背向被识别成正向'),(10448,1,'起始方向不稳'),(10503,2,'侧身被误读成转身'),(10265,2,'尾段姿态偏离'),(10196,0,'转向接近，前后位移漂移'),(10303,1,'前后移动幅度被放大')]
@lru_cache(None)
def font(size,bold):
 return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
ink='#eaf1fa';mute='#a6b8cf';grid='#314059'
cols=['#49e1ae','#ffb04d','#7ab3ff']
rgb=[tuple(bytes.fromhex(c[1:])) for c in cols]
def put(d,xy,s,size=21,color=ink,bold=False,anchor='lm'):
 d.text(xy,s,font=font(size,bold),fill=color,anchor=anchor)
def panel(num,id,j,title,a):
 i=list(a['ids']).index(id)
 clip=np.load(W/f'jepa/fail_{42+65*j+i}.npy',mmap_mode='r')
 p=np.stack([a[key][i] for key in ['truth','resnet'+str(j),'k6_space'+str(j)]])
 e=rot(p,p[0])
 y=yaw(p);y-=360*np.round((y[:,0:1]-y[0,0])/360)
 depth=-100*p[:,:,2]
 im=Image.new('RGB',(1360,768),'#0c1525');d=ImageDraw.Draw(im)
 put(d,(28,40),f'{num+1:02} / 09',23,cols[0],True)
 put(d,(153,40),f'动作 {id}    ·    外观 '+['原版','02','04'][j],24,ink,True)
 put(d,(1298,40),title,25,ink,True,'rm')
 d.line((28,76,1330,76),grid,2)
 put(d,(28,729),'合成测试片段   /   30 fps',18,mute)
 for k,label in enumerate(['VMD 真值','ResNet','V-JEPA']):
  x=524+298*k
  put(d,(x,112),label,22,cols[k],True,'mm')
  d.ellipse((x-48,142,x+48,238),fill='#142339',outline=grid,width=2)
  put(d,(x,260),'面向镜头为 0°' if k==0 else f'旋转超 90°   {(e[k]>90).mean()*100:.1f}%',17,mute,False,'mm')
  put(d,(x,284),'俯视朝向' if k==0 else '三轴合成角误差',15,mute,False,'mm')
 xx=np.linspace(485,1306,240).round().astype(int)
 tracks=[]
 for data,top,label,step in [(y,358,'偏航角  /  °     连续展开，保留转圈',90),(depth,570,'相对深度  /  cm     正值靠近镜头',25)]:
  put(d,(396,top-34),label,20,ink,True)
  lo=step*np.floor(data.min()/step);hi=step*np.ceil(data.max()/step)
  yy=(top+124*(hi-data)/max(1,hi-lo)).round().astype(int)
  tracks.append(yy)
  for v in np.linspace(lo,hi,3):
   py=top+124*(hi-v)/max(1,hi-lo)
   d.line((485,py,1306,py),grid,1);put(d,(467,py),f'{v:.0f}',16,mute,False,'rm')
  for t in range(9):
   x=485+821*t/8
   d.line((x,top,x,top+124),grid,1)
   if top==570:put(d,(x,721),f'{t}s',16,mute,False,'mm')
  for k in range(3):d.line(list(zip(xx.tolist(),yy[k].tolist())),cols[k],3)
 bg=np.array(im)
 for f in range(240):
  frame=bg.copy()
  frame[102:678,28:352]=cv2.resize(clip[f,:,4:220],(324,576),interpolation=cv2.INTER_CUBIC)
  x=int(xx[f])
  for top,yy in zip([358,570],tracks):
   cv2.line(frame,(x,top-5),(x,top+129),(215,226,240),1,cv2.LINE_AA)
   for k in range(3):cv2.circle(frame,(x,int(yy[k,f])),5,rgb[k],-1,cv2.LINE_AA)
  for k in range(3):
   cx=524+298*k;u=np.deg2rad(y[k,f])
   cv2.arrowedLine(frame,(cx,190),(cx-round(40*np.sin(u)),190+round(40*np.cos(u))),rgb[k],5,cv2.LINE_AA,tipLength=.36)
   for b,(py,val) in enumerate([(324,y[k,f]),(536,depth[k,f])]):
    cv2.putText(frame,f'{val:+.0f}',(931+135*k,py+7),cv2.FONT_HERSHEY_DUPLEX,.69,rgb[k],1,cv2.LINE_AA)
  cv2.putText(frame,f'{f/30:.2f} s',(270,736),cv2.FONT_HERSHEY_DUPLEX,.62,(215,226,240),1,cv2.LINE_AA)
  yield frame
def movie():
 a=dict(np.load(B/'synthetic.npz'))
 pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1360x768','-r','30','-pix_fmt','rgb24','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(B/'failures.mp4')],stdin=subprocess.PIPE)
 for n,args in enumerate(cases):
  for f,frame in enumerate(panel(n,*args,a)):
   if n==3 and f==23:Image.fromarray(frame).save(B/'preview.png')
   pipe.stdin.write(frame.tobytes())
  print(n,flush=True)
 pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':movie()
