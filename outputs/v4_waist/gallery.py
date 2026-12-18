from score_waist import *
import subprocess,cv2 as cv
from PIL import Image,ImageDraw,ImageFont
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
def title(im,text,xy,col):
 ImageDraw.Draw(im).text(xy,text,font=font,fill=col)
def bars(im,x,y,vals):
 for j,(k,v) in enumerate(zip(['骨盆前倾 / 后倾','腰部前屈 / 反弓','臀部后推','胸部前顶'],vals)):
  y0=y+53*j;title(im,k,(x,y0),'white')
  title(im,'%+.2f'%v,(x+212,y0),'#71dfc6')
  dr=ImageDraw.Draw(im)
  dr.rectangle((x,y0+34,x+270,y0+40),fill='#485567')
  a=x+135 if j<2 else x
  dr.line((a,y0+37,a+(135 if j<2 else 270)*float(v),y0+37),fill='#62e2c3',width=7)
if __name__=='__main__':
 enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','976x576','-r','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'review.mp4')],stdin=subprocess.PIPE)
 x=np.load(P/'scores.npz')['x']
 for n,(k,i,f,_,_) in enumerate(json.load(open(H/'review.json'))):
  z=np.load(P/f'r{i}.npz')
  for j,t in enumerate(z['idx']):
   im=Image.new('RGB',(976,576),(21,30,44))
   im.paste(Image.fromarray(cv.resize(np.hstack([z['rgb'][j],z['side'][j]]),(672,576))))
   title(im,'%02d / 16    V4 #%d'%(n+1,i),(686,28),'white')
   title(im,['骨盆俯仰','腰部屈伸','臀部后推','胸部前顶'][k],(686,86),'#71dfc6')
   title(im,'该项屏蔽' if i in (184,722,947) else '保留',(686,123),'#ffbd77')
   bars(im,686,212,x[i,t])
   title(im,'训练机位    +    侧面',(686,484),'white')
   title(im,'帧 %03d   抽中 %03d'%(t,f),(686,528),'#ffbd77')
   enc.stdin.write(im.tobytes())
 enc.stdin.close();assert enc.wait()==0
