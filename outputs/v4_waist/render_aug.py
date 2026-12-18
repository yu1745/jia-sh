from augment import *
import subprocess
from PIL import Image,ImageDraw,ImageFont
ren=Renderer(indoor=True)
qc=json.loads((out/'qc.json').read_text())
cases=[(16,0,'The Feels'),(13,0,'FEARLESS'),(9,1,'Ditto'),(23,1,'Thumbs Up'),(24,2,'Give It To Me'),(22,2,'Tail')]
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
def title(text,h=42):
 im=Image.new('RGB',(1008,h),(19,25,36));d=ImageDraw.Draw(im)
 for x,s in text:d.text((x,h//2),s,font=font,fill=(227,239,255),anchor='mm')
 return np.asarray(im)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1008x1252','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'compare.mp4')],stdin=subprocess.PIPE)
pics=[]
for i,k,name in cases:
 assert next(q['safe'] for q in qc if q['i']==i)
 z=np.load(cache/f'{i}.npz');a=z['a'];s=z['sig'][:,:,k]
 t=int(np.argmax(gf(abs(s[2])-abs(s[0]),3)))
 A=Rotation.from_quat(a[0,t,13:17]*sign).as_matrix()
 angle=float(np.arctan2(-A[2,0],A[0,0]))
 c=cs[i].copy()
 shift=a[0,:,10:13].copy();shift[:,1]=0
 for u in (10,53,80):a[:,:,u:u+3]-=shift
 views=[]
 for v in [0,np.pi/2]:
  c.update(theta=angle+v,distance=2.94,aim=.95,height=.95,offset=0.,fov=44.)
  views.append(np.concatenate([ren.render(c,data=b) for b in a],axis=2))
 label=['局部扭胯','躯干前倾','向后送胯'][k]
 head=title([(504,f'{name}    #{i}     {label}      /      上排正面 · 下排侧面')],50)
 sub=title([(168,'原动作'),(504,'中等增强'),(840,'强增强')],50)
 for n in range(240):
  im=cv.resize(np.vstack([v[n] for v in views]),(1008,1152),interpolation=cv.INTER_CUBIC)
  frame=np.vstack([head,sub,im])
  if n==t:
   cv.imwrite(str(out/f'peak{i}.jpg'),frame[:,:,::-1])
   pics.append(cv.resize(np.vstack([head,sub,im[:576] if k==0 else im[576:]]),(504,338)))
  proc.stdin.write(frame.tobytes())
 print(i,t,s[:,t],flush=True)
proc.stdin.close();assert proc.wait()==0
cv.imwrite(str(out/'review.jpg'),np.vstack([np.hstack(pics[n:n+2]) for n in (0,2,4)])[:,:,::-1])
