from report import *
import subprocess,cv2
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
W=H.parents[1]/'work/rgb'
def frames(mode,c,h,w):
    a=cv2.imread(str(W/(mode+str(c['seed'])+'.png')))
    return a.reshape(10,h,10,w,3).transpose(0,2,1,3,4).reshape(100,h,w,3)
@lru_cache(None)
def font(size):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
def make():
    d=[np.load(H/(mode+'551.npz')) for mode in ('portrait','wide')]
    pipe=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1120x720','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'views.mp4')],stdin=subprocess.PIPE)
    for i in [1,3,6,9,16,24]:
        c=jobs[i]
        a=frames('portrait',c,256,144)
        b=frames('wide',c,144,256)
        data=np.stack([d[0]['gt'][i,:,2],d[0]['pred'][i,:,2],d[1]['pred'][i,:,2]])*100
        extent=max(15,np.ceil(abs(data).max()/10)*10)
        for t in range(100):
            im=Image.new('RGB',(1120,720),'#0c1726');draw=ImageDraw.Draw(im)
            def label(x,y,s,color='#ebf3ff',size=19):
                draw.text((x,y),s,font=font(size),fill=color,anchor='lm')
            def paste(x,y,img,w,h):
                im.paste(Image.fromarray(cv2.resize(img,(w,h))[:,:,::-1]),(x,y))
            label(32,38,'固定机位    /    连续 RGB 深度估计',size=26)
            label(807,38,f"VMD {c['id']}     帧 {c['start']+t}     {t/30:.2f} s",'#a9bace')
            paste(32,87,a[t],324,576)
            paste(395,87,b[t],512,288)
            label(32,686,'竖屏训练视角     9 : 16','#63eadd')
            label(932,146,'横屏测试','#ffbd6d',22)
            label(932,182,'16 : 9','#ffbd6d')
            label(932,241,'同一动作','#b3c4d9')
            label(932,273,'不同取景','#b3c4d9')
            label(395,420,'相对首帧深度  /  cm     正值表示远离镜头',size=19)
            u=min(24,t/4)
            for k in (-1,0,1):
                y=545-73*k
                draw.line((459,y,1084,y),fill='#2c455b')
                label(395,y,f'{k*extent:.0f}','#afc4db',16)
            x=np.linspace(459,1084,25)
            xc=459+625*u/24
            draw.line((xc,466,xc,628),fill='#738a9f')
            for k,(color,name) in enumerate([('#ffffff','基准'),('#63eadd','竖屏'),('#ffbd6d','横屏')]):
                y=545-73*data[k]/extent
                draw.line(list(zip(x,y)),fill=color,width=3)
                yc=np.interp(xc,x,y)
                draw.ellipse((xc-5,yc-5,xc+5,yc+5),fill=color)
                label(408+220*k,671,f'{name}   {np.interp(xc,x,data[k]):+.1f}',color,21)
            if t==35 and i==16:im.save(H/'preview.jpg',quality=95)
            pipe.stdin.write(im.tobytes())
    pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':make()

