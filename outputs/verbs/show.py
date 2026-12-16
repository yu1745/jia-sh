from pathlib import Path
import numpy as np,sys,json,subprocess,base64,cv2
from PIL import Image,ImageFont,ImageDraw
H=Path(__file__).resolve().parent;W=H.parents[1]/'work';P=W/'verbs'
sys.path.insert(0,str(H.parent/'spatial26'))
import stream
def select():
 d=np.load(H/'words256.npz');i=d['test_word'];a=d['test'];score=d['score']
 spread=np.bincount(np.unique(i+256*a[:,0])%256,minlength=256)
 rng=np.random.default_rng(42);rows=[]
 for k in rng.choice(np.flatnonzero(spread>=12),6,replace=False):
  for src in rng.choice(np.unique(a[i==k,0]),12,replace=False):
   m=rng.choice(np.flatnonzero((i==k)&(a[:,0]==src)))
   rows.append(dict(word=int(k),id=int(src),start=int(a[m,1]),score=float(score[m])))
 (H/'examples.json').write_text(json.dumps(rows,indent=2))
 return rows
def render(rows):
 # Render the 48-frame sample in a fixed front view, with framing adjusted for travel.
 jobs=[];bg=np.full((256,144,3),[238,239,237],dtype='uint8')
 bg64=base64.b64encode(cv2.imencode('.png',bg)[1]).decode()
 for num,row in enumerate(rows):
  k=row['id'];start=row['start']
  j=np.memmap(W/f'sixh/motion/{k}.bin','f',mode='r').reshape(-1,17,3)[start:start+48]
  delta=j[:,11:13].mean((0,1));delta[1]=0
  dist=4;z=j[:,:,2]-delta[2]+dist
  offset=float((j[:,:,0].min()+j[:,:,0].max())*.5-delta[0])
  aim=float((j[:,:,1].min()+j[:,:,1].max())*.5+.03)
  span=max(2.15,2.3*dist*((abs(j[:,:,0]-delta[0]-offset)+.23)/z).max()*16/9,2.3*dist*((abs(j[:,:,1]-aim)+.23)/z).max())
  jobs.append(dict(row,wear='01',sleeve='0',pants='0',seed=600000+num,black=False,theta=0,distance=dist,height=aim,aim=aim,offset=offset,fov=float(np.rad2deg(2*np.arctan(span/(2*dist)))),delta=delta.tolist(),key=1.6,ambient=2.1,light=0xffffff,az=1.2,tint=0xffffff,rough=.7,cut=None))
 def payload(i,c):
  a=np.memmap(W/f"sixh/motion/{c['id']}.raw",'f',mode='r').reshape(-1,87)[c['start']:c['start']+48]
  a=np.pad(a,((0,52),(0,0)),mode='edge')
  for k in [10,53,80]:a[:,k:k+3]-=np.array(c['delta'])/.105
  return json.dumps([i,c,bg64,base64.b64encode(a).decode()]).encode()
 def save(i,x):
  if x is None:raise ValueError(i)
  a=x.reshape(25,192,112,4,3).transpose(0,3,1,2,4).reshape(100,192,112,3)[:48,:,2:-2].copy()
  np.save(P/f'v{i}.npy',a)
 stream.payload=payload
 print(stream.render(jobs,save,1))
def video(rows):
 bg='#101c2a';white='#f3f7fa';aqua='#68dfc4';gray='#b3c5d5'
 w=1440;h=920
 pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','h264_nvenc','-preset','p4','-cq','17','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'examples.mp4')],stdin=subprocess.PIPE)
 for g in range(6):
  batch=rows[g*12:g*12+12];word=batch[0]['word']
  im=Image.new('RGB',(w,h),bg);d=ImageDraw.Draw(im)
  def text(x,y,s,size,c=white,b=False):d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size),anchor='lm',fill=c)
  text(34,42,f'动作词   {word:03}',32,aqua,True);text(300,43,'同一词下的 12 份不同 VMD    /    测试集随机抽样',22)
  text(1305,43,f'0{g+1}  /  06',22,gray)
  slots=[]
  for j,r in enumerate(batch):
   x=34+(j%6)*232;y=84+(j//6)*388
   text(x+2,y+363,f"VMD {r['id']}    ·    {r['start']/30:.1f} s",16,gray)
   a=np.load(P/f'v{g*12+j}.npy')
   slots.append((x,y,[cv2.resize(f,(196,348),interpolation=cv2.INTER_CUBIC) for f in a]))
  text(34,882,'原速一次    /    半速回放一次',17,gray)
  for t in range(144):
   f=t if t<48 else (t-48)//2
   frame=np.array(im)
   for x,y,a in slots:frame[y:y+348,x:x+196]=a[f]
   cv2.rectangle(frame,(353,881),(1389,885),(49,72,93),-1)
   cv2.rectangle(frame,(353,881),(353+round(1036*(f+1)/48),885),(104,223,196),-1)
   if t==24:cv2.imwrite(str(P/f'grid{g}.jpg'),cv2.resize(frame,(720,460))[:,:,::-1])
   pipe.stdin.write(frame.tobytes())
 pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':
 rows=select()
 if 'video' not in sys.argv:render(rows)
 video(rows)

