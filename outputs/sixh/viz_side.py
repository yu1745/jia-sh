from ros import col,white,muted,teal,colors,grid,border,bg,font,line,dot,trace,P,rotation,axes,cv2,Image,ImageDraw,np,subprocess,Path
import csv
h=Path(__file__).resolve().parent
cache=h.parents[1]/'work/sixh'
cases=[(141,'接近关节误差中位数'),(5,'大幅转身'),(103,'大幅前后移动'),(54,'深度误差最大')]
gold=col('ffbf5b');aqua=col('54eada');panel=col('122338')
edges=[(0,1),(0,2),(0,3),(3,4),(3,5),(3,6),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
def text(img,labels):
 im=Image.fromarray(img); d=ImageDraw.Draw(im)
 for x,y,s,c,sz,bold,*anchor in labels:d.text((x,y),s,font=font(sz,bold),fill=c,anchor=anchor[0] if anchor else 'lm')
 return np.array(im)
def drawcase(num,ix,title):
 z=np.load(cache/f'clip{ix}.npz');a=z['actual'];b=z['model']
 base=np.full((864,1600,3),bg,np.uint8)
 labels=[(24,38,f'0{num} / 04',aqua,23,True),(137,38,title,white,21,True),(462,38,'局部骨架',white,23,True),(658,39,'真值',gold,18,True),(752,39,'预测',aqua,18,True),(887,38,'髋部六轴  /  ROS',white,23,True),(1200,39,'虚线  真值',gold,17,True),(1322,39,'实线  预测',aqua,17,True),(1572,39,f'片段 {ix:03}',muted,17,False,'rm')]
 for x,c in [(635,gold),(730,aqua)]:dot(base,[x,39],6,c)
 line(base,[0,76],[1600,76],border);line(base,[855,12],[855,839],border);line(base,[440,12],[440,839],border)
 labels.append((462,104,'侧视投影 · 躯干对齐 · 向右为前',muted,16,False))
 for k,s in enumerate(['X 前','Y 左','Z 上']):labels.append((892+k*74,106,s,colors[k],17,True))
 labels.append((1570,106,'位置按米显示 · 同一比例',muted,15,False,'rm'))
 # Local skeleton camera projection
 proj=np.stack([z['gt'],z['pred']])[...,[2,1]]*[-1,-1]
 lo=proj.min((0,1,2));hi=proj.max((0,1,2))
 sk=(proj-(lo+hi)/2)*min(356/(hi-lo)[0],416/(hi-lo)[1])+[648,356]
 for j in range(5):line(base,[468,153+j*102],[827,153+j*102],grid)
 # Common metric scale for predicted and reference displacements
 pos=np.stack([a[:,:3],b[:,:3]])@P.T
 lo=pos.min((0,1));hi=pos.max((0,1))
 scale=min(350/max(hi[0]-lo[0],.1),121/max(hi[1]-lo[1],.1),330)
 origin=np.array([1231,288])-(hi+lo)/2*scale
 pts=pos*scale+origin
 plane=base[131:447,870:1584]
 for j in range(-60,61):
  for axis in (0,1):
   mid=origin-[870,131]+P[:,axis]*.25*j*scale;v=P[:,1-axis]*2200
   line(plane,mid-v,mid+v,border if j==0 else grid)
 dot(base,origin,4,muted)
 for k,(key,s,unit) in enumerate([('err','局部关节误差','mm'),('depth','中心深度误差','mm'),('rotation_error','髋部旋转误差','°')]):
  y=614+k*53
  labels.extend([(464,y,s,muted,17,False),(824,y,f"{z[key].mean():.1f} {unit}",white,22,True,'rm')])
 labels.append((463,571,'片段平均',aqua,16,True));line(base,[463,590],[825,590],border)
 graphs=[]
 for k,s in enumerate(['X  前后','Y  左右','Z  上下','Roll  侧倾','Pitch  俯仰','Yaw  偏航']):
  x=878+237*(k%3);y=462+157*(k//3)
  base[y:y+146,x:x+226]=panel
  line(base,[x,y],[x+65,y],colors[k%3],2)
  labels.append((x+12,y+23,s,white,16,True))
  v=np.stack([a[:,k],b[:,k]])
  low,high=v.min(),v.max();span=max(high-low,.08 if k<3 else 15)
  yy=y+83-(v-(low+high)/2)/span*64
  xx=np.linspace(x+11,x+214,100)
  for yy0 in [y+47,y+83,y+119]:line(base,[x+10,yy0],[x+215,yy0],grid)
  for start in range(0,99,5):trace(base,np.c_[xx,yy[0]][start:start+4],gold,2)
  trace(base,np.c_[xx,yy[1]],aqua,2)
  graphs.append((x,y,xx,yy))
 labels.extend([(465,808,'RGB   /   单次推理',white,16,True),(465,835,'100 帧  ·  未见舞蹈测试集',muted,15,False),(887,815,'原始帧',muted,16,False)])
 base=text(base,labels)
 for i in range(100):
  frame=base.copy();labels=[]
  frame[77:845,:432]=cv2.resize(z['img'][i,:,:,::-1],(432,768),interpolation=cv2.INTER_CUBIC)
  for idx,color in [(0,gold),(1,aqua)]:
   points=sk[idx,i]
   for j,k in edges:line(frame,points[j],points[k],color,5 if idx==0 else 3)
   for j,p in enumerate(points):dot(frame,p,5 if j not in (1,2) else 3,color)
  for idx,color in [(0,gold),(1,aqua)]:
   if i>0:trace(frame,pts[idx,:i+1],color,2)
  p=pts[0,i];dot(frame,p,6,gold)
  for v in rotation(a[i,3:]):
   d=P@v
   for j in range(0,103,10):line(frame,p+d*j,p+d*(j+5),gold,3)
   dot(frame,p+104*d,5,gold)
  for xy,s,c in axes(frame,pts[1,i],rotation(b[i,3:]),104):labels.append((*xy,s,c,17,True,'mm'))
  for k,(x,y,xx,yy) in enumerate(graphs):
   line(frame,[xx[i],y+44],[xx[i],y+121],muted)
   for j,colr in enumerate((gold,aqua)):dot(frame,[xx[i],yy[j,i]],4,colr)
   for u,clr,dx in [(a,gold,103),(b,aqua,214)]:
    value=f'{u[i,k]:+.3f} m' if k<3 else f'{u[i,k]:+.1f}°'
    labels.append((x+dx,y+132,value,clr,15,True,'rm'))
  line(frame,[1020,815],[1569,815],border,4);line(frame,[1020,815],[1020+549*i/99,815],aqua,4)
  labels.append((999,815,f'{i+1:03}',white,18,True,'rm'))
  frame=text(frame,labels)
  if i==52:cv2.imwrite(str(cache/f'side_{ix}.jpg'),frame)
  yield frame
if __name__=='__main__':
 pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1600x864','-pix_fmt','bgr24','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(h/'test_ros_side.mp4')],stdin=subprocess.PIPE)
 for n,(ix,title) in enumerate(cases,1):
  for frame in drawcase(n,ix,title):pipe.stdin.write(frame.tobytes())
 pipe.stdin.close();assert pipe.wait()==0
 subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(h/'test_ros_side.mp4'),'-vf','setpts=2*PTS,fps=30','-c:v','libx264','-preset','veryfast','-crf','15','-movflags','+faststart',str(h/'test_ros_side_slow.mp4')],check=True)

