from remix import *
import subprocess
ren=Renderer(indoor=True)
movie=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','896x842','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path/'review.mp4')],stdin=subprocess.PIPE)
pics=[]
for i in samples:
 c,b,y,m=fetch(i);a=motion(c)
 u=positions(c,a)[0];v=positions(c,b)[0]
 old=pd.labels(u,slice(0,240),c['theta'])[:,13]
 assert np.allclose(pd.labels(v,slice(0,240),c['theta'])[:,13],y,atol=1e-5)
 f=int(np.argmax(abs(y-old)))
 left=ren.render(c,data=a);right=ren.render(c,data=b)
 print(i,m['active'],round(m['slip'],4),f,round(float(old[f]),2),round(float(y[f]),2),flush=True)
 start=max(0,min(150,f-45))
 seq=np.hstack([left[f],right[f],right[max(f-6,0)],right[min(f+6,239)]])
 pic=cv.resize(seq,(416,178))
 cv.putText(pic,f'{i} {old[f]:+.2f} / {y[f]:+.2f}',(3,16),0,.5,(255,45,20),1)
 pics.append(pic)
 frame=np.zeros((842,896,3),'u1')
 for k in range(start,start+90):
  frame[:74]=(18,30,43)
  for n,(name,z) in enumerate([('Original',old),('Remix',y)]):
   cv.putText(frame,f'#{i}  {name}  {z[k]:+.2f}',(12+448*n,37),0,.8,(250,250,250),2,cv.LINE_AA)
   x=224+448*n
   cv.rectangle(frame,(x,49),(int(x+z[k]*190),63),(65,221,186),-1)
   for t in [-.35,.35]:cv.line(frame,(int(x+t*190),45),(int(x+t*190),67),(255,179,73),2)
  frame[74:]=cv.resize(np.hstack([left[k],right[k]]),(896,768))
  movie.stdin.write(frame.tobytes())
movie.stdin.close();assert movie.wait()==0
cv.imwrite(str(path/'review.jpg'),np.vstack([np.hstack(pics[n:n+2]) for n in range(0,16,2)])[:,:,::-1])
