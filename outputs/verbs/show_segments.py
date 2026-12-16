from show import *
def render_long(rows):
 import renderer,inspect
 from scipy.ndimage import gaussian_filter1d
 # Isolate a 432 x 768 preview renderer from the low-resolution training renderer.
 def build(mode):
  renderer.build(mode)
  js=(renderer.P/'scene.js').read_text(encoding='utf8')
  js=js.replace('L=144,A=256','L=432,A=768').replace('1440','4320').replace('2560','7680')
  (renderer.P/'preview.js').write_text(js,encoding='utf8')
  b=(renderer.P/'build.cjs').read_text().replace('scene.js','preview.js').replace('page.html','preview.html')
  (renderer.P/'preview.cjs').write_text(b)
  subprocess.run(['node',str(renderer.P/'preview.cjs')],check=True)
 def convert(buf):
  return np.frombuffer(buf,np.uint8).reshape(7680,4320,4)[::-1,:,:3].reshape(10,768,10,432,3).transpose(0,2,1,3,4).reshape(100,768,432,3)
 env=dict(vars(stream),build=build,convert=convert)
 exec(inspect.getsource(stream.render).replace('1440*2560','4320*7680').replace('page.html','preview.html'),env)

 jobs=[];bg=np.full((256,144,3),[238,239,237],dtype='uint8')
 bg64=base64.b64encode(cv2.imencode('.png',bg)[1]).decode()
 for num,row in enumerate(rows):
  k=row['id'];start=row['start']
  j=np.memmap(W/f'sixh/motion/{k}.bin','f',mode='r').reshape(-1,17,3)[row['origin']:row['origin']+400]
  follow=gaussian_filter1d(j[:,11:13].mean(1),15,axis=0)
  follow[:,1]=0
  j=j-follow[:,None]
  delta=j[:,11:13].mean((0,1));delta[1]=0
  dist=4;z=j[:,:,2]-delta[2]+dist
  offset=float((j[:,:,0].min()+j[:,:,0].max())*.5-delta[0])
  aim=float((j[:,:,1].min()+j[:,:,1].max())*.5+.03)
  span=max(2.15,2.3*dist*((abs(j[:,:,0]-delta[0]-offset)+.23)/z).max()*16/9,2.3*dist*((abs(j[:,:,1]-aim)+.23)/z).max())
  jobs.append(dict(row,wear='01',sleeve='0',pants='0',seed=600000+num,black=False,theta=0,distance=dist,height=aim,aim=aim,offset=offset,fov=float(np.rad2deg(2*np.arctan(span/(2*dist)))),delta=(delta+follow[start-row["origin"]:start-row["origin"]+100]).tolist(),key=1.6,ambient=2.1,light=0xffffff,az=1.2,tint=0xffffff,rough=.7,cut=None))
 def payload(i,c):
  a=np.memmap(W/f"sixh/motion/{c['id']}.raw",'f',mode='r').reshape(-1,87)[c['start']:c['start']+100]
  a=np.pad(a,((0,0),(0,0)),mode='edge')
  for k in [10,53,80]:a[:,k:k+3]-=np.array(c['delta'])/.105
  return json.dumps([i,c,bg64,base64.b64encode(a).decode()]).encode()
 def save(i,x):
  if x is None:raise ValueError(i)
  a=x
  np.save(P/f'boundary{i}.npy',a)
 env["payload"]=payload
 print(env["render"](jobs,save,1))

def examples():
 bank=np.load(P/'adaptive_scores.npz')
 candidates=[]
 for key,s in bank.items():
  k,start=map(int,key.split('_'))
  if len(s)<600:continue
  t=(len(s)-400)//2
  rows=segs[segs[:,0]==k]
  n=((rows[:,1]>start+t)&(rows[:,1]<start+t+400)).sum()
  candidates.append((n,k,start+t,s[t:t+400]))
 candidates.sort(key=lambda c:(c[0],c[1]))
 return [candidates[round(q*(len(candidates)-1))] for q in [.5,.9,.1]]
def draw(cases):
 pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-','-c:v','h264_nvenc','-cq','17','-preset','p4','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'segmentation.mp4')],stdin=subprocess.PIPE)
 white='#eef4ff';gray='#9db3c7';teal='#60e4cb'
 for index,(count,k,start,s) in enumerate(cases):
  a=np.concatenate([np.load(P/f'boundary{4*index+i}.npy') for i in range(4)])
  rows=segs[(segs[:,0]==k)&(segs[:,1]<start+400)&(segs[:,2]>start)]
  print(index,k,start,count)
  im=Image.new('RGB',(1280,720),'#101d2d');d=ImageDraw.Draw(im)
  def text(x,y,label,size,c=white,b=False):d.text((x,y),label,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size),anchor='lm',fill=c)
  text(448,53,'自动动作切分',32,white,True);text(1010,55,f'VMD {k}    /    0{index+1} · 03',18,gray)
  text(448,106,['中位密度','密集片段','稀疏片段'][index]+f'    ·    13.3 秒内检测到 {count} 个切点',21,teal)
  text(448,234,'边界得分',18,gray);text(996,234,'峰值筛选阈值  1.30',16,gray)
  xx=lambda f:450+round(780*f/400)
  yy=lambda v:round(364-36*np.clip(v,-1.7,2.7))
  for v in [-1,0,1.3,2]:
   d.line((450,yy(v),1230,yy(v)),fill='#995c3e' if v==1.3 else '#273d55',width=1)
  d.line([(xx(i),yy(v)) for i,v in enumerate(s)],fill='#9cc2fc',width=2)
  text(448,467,'自主切分',19,teal,True)
  for j,(_,lo,hi) in enumerate(rows):
   l=max(lo-start,0);r=min(hi-start,400)
   d.rectangle((xx(l),496,xx(r)-2,536),fill=['#206561','#334c68'][j%2])
   if l>0:d.line((xx(l),270,xx(l),538),fill='#65decb',width=1)
   if xx(r)-xx(l)>52:d.text(((xx(l)+xx(r))/2,515),f'{(hi-lo)/30:.1f}s',font=ImageFont.truetype('C:/Windows/Fonts/consola.ttf',17),anchor='mm',fill=white)
  text(448,577,'固定窗口    /    每 1.6 秒',18,gray)
  for j in range(0,400,48):d.rectangle((xx(j),604,xx(min(j+48,400))-2,630),fill='#42556d')
  text(448,672,'黄线为当前时间，绿色竖线为检测切点。段长按完整动作段计算。',16,gray)
  text(20,30,'跟随视角',17,gray)
  base=np.array(im)
  for i,frame in enumerate(a):
   out=base.copy();out[:,:405]=cv2.resize(frame,(405,720),interpolation=cv2.INTER_CUBIC)
   cv2.putText(out,'FOLLOW CAM',(20,34),cv2.FONT_HERSHEY_DUPLEX,.55,(74,96,109),1,cv2.LINE_AA)
   j=np.searchsorted(rows[:,1],i+start,side='right')-1
   _,lo,hi=rows[j]
   cv2.rectangle(out,(xx(max(0,lo-start)),496),(xx(min(400,hi-start))-2,536),(97,232,210),2)
   cv2.line(out,(xx(i),261),(xx(i),638),(255,196,86),3)
   cv2.putText(out,f'{(i+start)/30:06.2f}s    /    {(i+start-lo)/30:.2f}  of  {(hi-lo)/30:.2f}s',(450,184),cv2.FONT_HERSHEY_DUPLEX,.88,(250,220,149),2,cv2.LINE_AA)
   if i==200:cv2.imwrite(str(P/f'boundary{index}.jpg'),cv2.resize(out,(768,432))[:,:,::-1])
   pipe.stdin.write(out.tobytes())
 pipe.stdin.close();assert pipe.wait()==0
segs=np.loadtxt(H/'adaptive_test_segments.csv',skiprows=1,delimiter=',')[:,:3].astype(int)
cases=examples()
if 'video' not in sys.argv:render_long([dict(id=k,start=start+j*100,origin=start) for _,k,start,_ in cases for j in range(4)])
draw(cases)
