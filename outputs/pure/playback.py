from pathlib import Path
import cv2,numpy as np,subprocess,json
from PIL import Image,ImageFont,ImageDraw
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';Q=W/'pure'
def video():
 jobs=json.loads((H.parent/'distill/full.json').read_text())
 codes=['02','04']
 target=np.load(H.parent/'distill/full_vectors.npz')['target']
 preds=np.load(Q/'predictions.npz')
 assert len(jobs)==65 and len(preds['full02_long'])==65
 stats=np.stack([np.stack([(preds['full'+a+'_'+m]*target).sum(-1) for m in ['prior','long']]) for a in codes])
 delta=(stats[:,1]-stats[:,0]).mean((0,2))
 ids=np.argsort(delta)[[32,6,58]]
 pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1360x820','-r','30','-i','-','-c:v','h264_nvenc','-preset','p4','-cq','18','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'held.mp4')],stdin=subprocess.PIPE)
 white='#eef4ff';gray='#b3c5d5';colors=['#f3ac63','#5ce8ce']
 for case,i in enumerate(ids):
  k=jobs[i]['id']
  print(case,k,float(delta[i]))
  frames=[np.load(Q/f'held/{k}_{a}.npy',mmap_mode='r') for a in codes]
  im=Image.new('RGB',(1360,820),'#101d2d');d=ImageDraw.Draw(im)
  def text(x,y,s,size,col=white,b=False,anchor='lm'):
   d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size),anchor=anchor,fill=col)
  text(36,43,'未见外观   /   连续动作蒸馏',29,white,True)
  text(1315,43,f'VMD {k}    ·    '+['增益中位','增益第 10 百分位','增益第 90 百分位'][case]+f'    ·    0{case+1} / 03',19,gray,False,'rm')
  for j,a in enumerate(codes):
   x=238+j*476
   d.rectangle((x,88,x+407,752),fill='#192c41')
   text(x+16,116,'外观  '+a,20,white,True)
   for l,tag in enumerate(['上一轮','纯 RGB']):text(x+141+l*131,116,f'{tag}  {stats[j,l,i].mean():.3f}',15,colors[l],True)
   for h in [0,.5,1]:
    y=701-h*113;d.line((x+44,y,x+390,y),fill='#385067')
    text(x+10,y,f'{h:.1f}',14,gray)
   for l in range(2):
    d.line([(x+44+t*346/59,701-113*max(-.38,v)) for t,v in enumerate(stats[j,l,i])],fill=colors[l],width=3)
  text(35,783,'折线为各时刻与教师的余弦相似度，顶部数字为 8 秒均值。两列使用相同动作和机位。',17,gray)
  base=np.array(im)
  for t in range(240):
   frame=base.copy()
   for j,a in enumerate(frames):
    x=238+j*476
    frame[142:558,x+87:x+321]=cv2.resize(a[t],(234,416),interpolation=cv2.INTER_CUBIC)
    u=round(x+44+(t//4)*346/59)
    cv2.line(frame,(u,573),(u,747),(247,248,255),1)
   cv2.putText(frame,f'{t/30:04.2f} / 8.00 s',(1098,793),cv2.FONT_HERSHEY_DUPLEX,.72,(213,231,247),1,cv2.LINE_AA)
   if t==120 and case==0:cv2.imwrite(str(H/'preview.jpg'),frame[:,:,::-1])
   pipe.stdin.write(frame.tobytes())
 pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':video()
