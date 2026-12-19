"""Burn unified actions, step reference, V4 yaw/pitch and mix roll into MP4s."""
from pathlib import Path
from real_clips import KEYS
from functools import lru_cache
import cv2,numpy as np,subprocess,json,sys
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[2]
base=root/'artifacts/action_query'
signed='--signed' in sys.argv
focus='--focus' in sys.argv
grid5='--grid5' in sys.argv or focus
dance='--dance' in sys.argv or grid5
roll8='--roll8' in sys.argv or dance
out=base/'knee'/('native_focus' if focus else 'native_grid5' if grid5 else 'native_dance' if dance else 'native_roll8' if roll8 else 'native_signed' if signed else 'native')
out.mkdir(exist_ok=True)
keys=dict(korean='hip',full2='second',red='wide',portrait='wide',real='v4_full',full1='first',black='occlusion')
def color(s):return tuple(bytes.fromhex(s)[::-1])
colors=list(map(color,['58f1cd','ffb362','82c7ff','f79ae0','ff8570','59e0ff','ffe36a']))
white=(255,255,255);grey=(225,217,207);ink=(31,19,9)
@lru_cache(40)
def font(h):return ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',h)
@lru_cache(9000)
def glyph(s,h,c):
 f=font(h);l,t,r,b=f.getbbox(s)
 img=Image.new('L',(r-l,b-t))
 ImageDraw.Draw(img).text((-l,-t),s,font=f,fill=255)
 return np.uint8(np.array(img)[:,:,None]*(np.array(c)-ink)/255+ink)
def values(key,n,fps):
 t=np.arange(n)/fps
 csv=lambda d,name:np.loadtxt(base/d/(name+'.csv'),delimiter=',',skiprows=1)
 if grid5:
  if focus and key!='black':raise ValueError('The fixed portrait comparison is only for the occlusion clip')
  data=csv('grid5/real',key+'_portrait' if focus else key)
  prev=csv('grid5/real',key)[:,1:6] if focus else data[:,7:12]
  assert abs(len(data)/30-n/fps)<.05 and len(prev)==len(data)
  track=np.array(json.loads((base/'natural'/f'{key}.json').read_text()))
  def resample(arr,h,angle=False):
   if angle:arr=np.unwrap(arr,period=360)
   xs=np.interp(h,np.arange(len(arr)),arr)
   return (xs+180)%360-180 if angle else xs
  tr=np.column_stack([resample(col,t*6-.5) for col in track.T])
  def sample(a):return np.column_stack([resample(c,t*30,i==1) for i,c in enumerate(a.T)])
  cur=sample(data[:,1:6]);ref=sample(prev)
  return zip(tr,np.c_[cur[:,1],cur[:,0],ref[:,1],ref[:,0]],ref[:,2],cur[:,2:],ref[:,2:])
 new=csv('roll8/grid' if roll8 else 'signed8' if signed else 'unified8',key);old=csv('knee',key+'_step');mix=csv('roll_view',key)
 path=root/'outputs'/('vision191/v4_full.npz' if key=='real' else 'semantic_v4/real/'+keys[key]+'.npz')
 axes=np.load(path)['axes'][:,[5,4]].astype(float)
 axes[:,0]=np.unwrap(axes[:,0],period=360)
 track=np.array(json.loads((base/'natural'/f'{key}.json').read_text()))
 interp=lambda a,h:np.stack([np.interp(h,np.arange(len(a)),v) for v in a.T],1)
 ang=interp(axes,t*30);ang[:,0]=(ang[:,0]+180)%360-180
 assert abs(len(new)/30-n/fps)<.05
 if dance:
  pair=csv('roll_scale/real_dance',key)
  assert len(pair)==len(new) and pair.shape[1]==4
  # Interpolate just the two pelvic angles onto the source frame timestamps.
  # Keep the existing action predictions and V4 yaw/pitch unchanged.
  mix=pair[:,[0,1]]
  actions=new[np.minimum(len(new)-1,np.floor(t*30+.5).astype(int)),1:].copy()
  actions[:,0]=np.interp(t,pair[:,0],pair[:,3])
  return zip(interp(track,t*6-.5),ang,np.interp(t,mix[:,0],mix[:,1]),actions,old[np.clip(np.floor((t*30-9.5)/10+.5).astype(int),0,len(old)-1),1:])
 return zip(interp(track,t*6-.5),ang,np.interp(t,mix[:,0],mix[:,-1]),new[np.minimum(len(new)-1,np.floor(t*30+.5).astype(int)),1:],old[np.clip(np.floor((t*30-9.5)/10+.5).astype(int),0,len(old)-1),1:])
def overlay(im,track,ang,roll,new,old):
 if roll8:legacy,roll=roll,new[0]
 H,W=im.shape[:2];s=min(H/(500 if grid5 and W>H else 600),W/335)
 def d(a):return round(a*s)
 def panel(x,y,w,h):
  w=d(w);h=d(h)
  # Reserve room for the native seek bar on a paused or full-screen video.
  safe=d(74 if dance and h>=d(90) else 56 if grid5 else 36)
  x=max(3,min(round(x)-w//2,W-w-3));y=max(3,min(round(y)-h//2,H-h-safe))
  tile=im[y:y+h,x:x+w]
  cv2.rectangle(tile,(0,0),(w-1,h-1),ink,-1)
  return x+w//2,y+h//2
 def text(x,y,label,c,h=12):
  g=glyph(label,d(h),c);a,b=g.shape[:2];x-=b//2;y-=a//2
  im[y:y+a,x:x+b]=g
 def bar(x,y,v,c,ref=None,vertical=False):
  size=d(25);r=d(3)
  def line(a,b,col,w):
   if vertical:cv2.line(im,(x,y+a),(x,y+b),col,w)
   else:cv2.line(im,(x+a,y),(x+b,y),col,w)
  line(-size,size,(90,81,75),2*r)
  a=-size if ref is not None else 0
  b=round(size*(2*v-1 if ref is not None else v))
  sign=-1 if vertical and ref is not None else 1
  if a!=b:line(a*sign,b*sign,c,2*r)
  mark=0 if ref is None else round(size*(2*ref-1))*sign
  if vertical:cv2.line(im,(x-2*r,y+mark),(x+2*r,y+mark),white,max(1,d(1.4)))
  else:cv2.line(im,(x+mark,y-2*r),(x+mark,y+2*r),white,max(1,d(1.4)))
 hx,hy,x,y,sx,sy,width,l=track
 ox=x*W;oy=min(y*H,H-d(66));length=min(l*H*.46,W*.22,H*.19)
 half=min(length*1.14,W*.29)
 if grid5:
  oy=min(oy,H-d(77)-max(d(19),length*.34))
  middle=np.clip(ox,d(148),W-d(157))
 if dance:
  ux=half*np.cos(np.deg2rad(legacy));uy=-half*np.sin(np.deg2rad(legacy))
  for c,r in [(ink,4.6),(white,2.1)]:
   for i in range(-8,8):
    a,b=i*.145,(i+.57)*.145
    cv2.line(im,(round(ox+a*ux),round(oy+a*uy)),(round(ox+b*ux),round(oy+b*uy)),c,d(r),cv2.LINE_AA)
 dx=half*np.cos(np.deg2rad(roll));dy=-half*np.sin(np.deg2rad(roll))
 for c,r in [(ink,6),(colors[6],4)]:cv2.line(im,(round(ox-dx),round(oy-dy)),(round(ox+dx),round(oy+dy)),c,d(r),cv2.LINE_AA)
 X,Y=panel(np.clip(ox,d(126),W-d(135)) if grid5 else ox,oy+max(d(19),length*.34),142 if roll8 else 94,22)
 text(X-d(28) if roll8 else X,Y,f'侧倾 {roll:+.1f}°',colors[6])
 if roll8:text(X+d(40),Y,('原 ' if focus else '旧 ' if grid5 else 'F ' if dance else '旧 ')+f'{legacy:+.1f}°',grey,10)
 if grid5:
  X,Y=panel(middle,oy-max(d(32),length*.5),192,23)
  yaw_y=Y
  text(X-d(77),Y,'偏航',colors[4]);bar(X-d(33),Y,ang[0]/180,colors[4])
  text(X+d(23),Y,f'{ang[0]:+.1f}°',colors[4],11)
  text(X+d(70),Y,f'{ang[2]:+.1f}°',grey,10)
  X,Y=panel(max(middle+d(128),ox+length*1.45),oy+length*.34,53,112)
  text(X,Y-d(44),'俯仰',colors[5]);bar(X,Y-d(7),ang[1]/40,colors[5],vertical=True)
  text(X,Y+d(31),f'{ang[1]:+.1f}°',colors[5],12)
  text(X,Y+d(45),f'{ang[3]:+.1f}°',grey,10)
  pitch_center=(X,Y)
 else:
  X,Y=panel(ox,oy-max(d(28),length*.5),159,24)
  text(X-d(61),Y,'偏航',colors[4]);bar(X-d(15),Y,ang[0]/180,colors[4]);text(X+d(45),Y,f'{ang[0]:+.1f}°',colors[4])
  X,Y=panel(ox+max(length*1.45,d(111)),oy+length*.43,56,96)
  text(X,Y-d(37),'俯仰',colors[5]);bar(X,Y,ang[1]/90,colors[5],vertical=True);text(X,Y+d(37),f'{ang[1]:+.1f}°',colors[5],11)
 for i,(cx,cy) in enumerate([(hx,hy-.045),(x-width*1.1,y+.22*l),(sx+width*1.1,sy+.15*l)]):
  if roll8 and i==0:continue
  c=colors[i];label=['扭胯','下蹲','摆臂'][i]
  if i==0 and signed:
   X,Y=panel(cx*W,cy*H,202,26)
   v=round(float(new[i]),2)
   text(X-d(81),Y,label,c);text(X-d(55),Y,'左',grey,10);text(X+d(43),Y,'右',grey,10)
   mid=X-d(6);dx=d(38)
   cv2.line(im,(mid-dx,Y),(mid+dx,Y),(90,81,75),d(6))
   end=mid+round(dx*(2*v-1))
   if end!=mid:cv2.line(im,(mid,Y),(end,Y),c,d(6))
   cv2.line(im,(mid,Y-d(6)),(mid,Y+d(6)),white,max(1,d(1.4)))
   text(X+d(74),Y,f'{v:.2f}',c)
  elif i==0:
   X,Y=panel(cx*W,cy*H,168,24)
   text(X-d(65),Y,label,c);bar(X-d(17),Y,new[i],c,old[i])
   text(X+d(32),Y,f'{new[i]:.2f}',c);text(X+d(65),Y,f'{old[i]:.2f}',grey,11)
  else:
   if grid5:
    if i==1:
     cx=min(cx,(middle-d(123))/W)
    else:
     cy=min(cy,(pitch_center[1]-d(121))/H,(yaw_y-d(72))/H)
   X,Y=panel(cx*W,cy*H,43,113)
   text(X,Y-d(45),label,c);bar(X,Y-d(7),new[i],c,old[i],True)
   text(X,Y+d(32),f'{new[i]:.2f}',c);text(X,Y+d(47),f'{old[i]:.2f}',grey,11)
def render(key,*,out=out,values=values,overlay=overlay):
 src=base/('v3' if key=='portrait' else 'v2')/(key+'.mp4')
 cap=cv2.VideoCapture(str(src))
 W,H,fps,n=[round(cap.get(i)) for i in [3,4,5,7]]
 final=out/(key+'.mp4');temp=out/(key+'.part.mp4')
 cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-i',str(src),'-map','0:v','-map','1:a','-c:a','copy','-c:v','h264_nvenc','-preset','p4','-cq','18','-b:v','0','-g',str(fps*2),'-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
 with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
  for i,row in enumerate(values(key,n,fps)):
   ok,frame=cap.read();assert ok,(key,i)
   overlay(frame,*row)
   if i==round(fps*(79 if grid5 and key=='black' else 13)):cv2.imwrite(str(out/(key+'.jpg')),frame)
   p.stdin.write(memoryview(frame))
  p.stdin.close();assert p.wait()==0
 cap.release()
 temp.replace(final);print(key,n,final.stat().st_size,flush=True)
if __name__=='__main__':
 for key in [a for a in sys.argv[1:] if a not in ('--signed','--roll8','--dance','--grid5','--focus')] or (['black'] if focus else KEYS):
  if (signed or roll8) and not grid5:
   import time
   for _ in range(300):
    if (base/('roll8/grid' if roll8 else 'signed8')/f'{key}.csv').exists():break
    time.sleep(1)
  render(key)
