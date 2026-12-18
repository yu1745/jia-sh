from gallery import *
q=np.load(H/'waist_real.npz')
a=q['q'];old=np.load(H/'v4_real.npz')
src=Path.home()/'Downloads/视觉.mp4'
v=cv.VideoCapture(str(src))
enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','912x940','-r','30','-i','-','-i',str(src),'-t','22','-map','0:v','-map','1:a','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-c:a','aac',str(H/'real.mp4')],stdin=subprocess.PIPE)
for i in range(660):
 ok,f=v.read();assert ok
 im=Image.new('RGB',(912,940),(21,30,44));im.paste(Image.fromarray(f[:,:,::-1]))
 title(im,'V4    腰胯实验     %.2f s'%(i/30),(622,42),'white')
 bars(im,622,140,a[i,32:])
 title(im,'原版       重训版',(714,480),'#ffbd77')
 for j,(k,name) in enumerate([(4,'弯腰'),(5,'后仰'),(6,'挺胸'),(13,'扭胯')]):
  title(im,name,(622,535+j*50),'white')
  title(im,'%+.2f      %+.2f'%(old['q'][i,k],a[i,k]),(714,535+j*50),'#71dfc6')
 title(im,'俯仰',(622,755),'white')
 title(im,'%+.1f°    %+.1f°'%(old['axes'][i,4],q['axes'][i,4]),(714,755),'#ffbd77')
 enc.stdin.write(im.tobytes())
enc.stdin.close();assert enc.wait()==0
