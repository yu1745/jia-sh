from viz_test import *
import sys
cv2.setNumThreads(1)
def sk(im,xy,th):
 pts=[tuple(v) for v in np.rint(xy).astype(np.int32)]
 def color(j):return white if j in [0,3,4] else aqua if j%2 else gold
 for w in [th+2,th]:
  for i,j in edges:
   c=white if (i,j) in [(5,6),(11,12)] else color(j)
   cv2.line(im,pts[i],pts[j],c if w==th else bg,w,cv2.LINE_AA)
 for i,p in enumerate(pts):
  cv2.circle(im,p,th+2,bg,-1,cv2.LINE_AA)
  cv2.circle(im,p,th+1,color(i),-1,cv2.LINE_AA)
def run(src):
 name=src.stem;wide='BV1rRh' in name
 d=np.load(cache/(name+'_best.npz'));uv=d['uv'];z=d['pose'];n=len(z)
 yaw=d['result'][:,7];other=np.load(cache/(name+'_rgb18_1_end.npz'))['result'][:,7]
 base=np.full((852,1000,3),bg,np.uint8)
 labels=[(501,29,'基线预测   /   原片叠加二维关节',white,19,True),(856,29,'左侧',aqua,16,True),(925,29,'右侧',gold,16,True),(502,80,'正视',white,19,True),(502,429,'侧视',white,19,True),(500,772,'偏航角   /   基线',muted,17,False),(500,814,'预训练微调   /   1,600 步',teal,17,False)]
 for cy in [224,573]:
  for i in range(-4,5):line(base,(740+i*44,cy-155),(740+i*44,cy+155),grid)
  for i in range(-3,4):line(base,(560,cy+44*i),(920,cy+44*i),grid)
  line(base,(560,cy),(920,cy),border)
 for y in [55,398,746]:line(base,(495,y),(986,y),border)
 if wide:
  labels+=[(15,295,'模型输入区域   /   下方灰色为补边',muted,17,False)]
  base[718:846,90:390]=100
 base=text(base,labels)
 uv[:,:,0]=(uv[:,:,0]*112-2)/108
 uv=uv*([300,534] if wide else [480,852])+([90,312] if wide else [0,0])
 cap=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(src),'-vf','fps=30','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
 pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1000x852','-r','30','-i','-','-i',str(h/(name+'_ros.mp4')),'-filter_complex','[1:v]crop=920:852:iw-920:0,setpts=PTS-STARTPTS[r];[0:v]format=yuv420p[l];[l][r]hstack=inputs=2:shortest=1[v]','-map','[v]','-map','1:a:0','-c:v','h264_nvenc','-preset','p4','-cq','19','-b:v','0','-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart','-t',str(n/30),str(h/(name+'_diag.mp4'))],stdin=subprocess.PIPE)
 for i in range(n):
  im=base.copy()
  frame=np.frombuffer(cap.stdout.read(852*480*3),np.uint8).reshape((480,852,3) if wide else (852,480,3))
  if wide:
   im[:270,:480]=cv2.resize(frame,(480,270))
   im[312:712,90:390]=cv2.resize(frame[:,246:606],(300,400))
  else:im[:,:480]=frame
  sk(im[:,:480],uv[i],2)
  for axis,cy,sg in [(0,224,1),(2,573,-1)]:sk(im,z[i][:,[axis,1]]*[sg*155,-155]+[740,cy],3)
  for v,y,c in [(yaw[i],781,white),(other[i],823,teal)]:
   cv2.putText(im,f'{(v+180)%360-180:+6.1f} deg',(795,y),cv2.FONT_HERSHEY_DUPLEX,.75,c,1,cv2.LINE_AA)
  pipe.stdin.write(im.tobytes())
  if i%1000==0:print(name,i)
 pipe.stdin.close();cap.stdout.close();assert pipe.wait()==0
if __name__=='__main__':
 for src in sorted(h.parent.glob('BV*.mp4')):run(src)
