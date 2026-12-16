from clips import *
import subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(n):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
def render(method,seed):
    data=np.load(H/f'{method}{seed}.npz')
    p,g=data['pred'],data['gt']
    err=np.linalg.norm(g-p,axis=-1).mean(2)*1000
    links=[(0,3),(3,4),(4,5),(4,6),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
    def skeleton(draw,j,origin):
        proj=np.array([[.91,-.071],[0,-.985],[.415,.155]])
        xy=j@proj*238+origin
        for a,b in links:
            col='#5ad8cf' if a in [5,7,11,13] and b not in (6,12) else '#feaf6b' if a in [6,8,12,14] else '#d3e2f5'
            draw.line([tuple(xy[a]),tuple(xy[b])],fill=col,width=6)
        for eye in (1,2):draw.line([tuple(xy[0]),tuple(xy[eye])],fill='#8095ae',width=2)
        for k,(x,y) in enumerate(xy):
            radius=13 if k==0 else 4
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill='#f0f5ff')
    pipe=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x720','-r','30','-i','-','-c:v','h264_nvenc','-preset','p5','-rc','constqp','-qp','16','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'motion.mp4')],stdin=subprocess.PIPE)
    # Show median, easy and hard cases for each held-out motion.
    order=[]
    for group in [0,16]:
        ranks=np.argsort(err[group:group+16].mean(1))+group
        order.extend(ranks[[7,0,15]])
    for idx,i in enumerate(order):
        c=jobs[i+16];clip=frames(c)
        for t in range(100):
            im=Image.new('RGB',(1200,720),'#0c1827');d=ImageDraw.Draw(im)
            def label(x,y,s,size=19,col='#f4f7fb'):d.text((x,y),s,font=font(size),fill=col,anchor='lm')
            label(30,40,'连续 RGB   /   三维动作重建',28)
            label(683,40,'左侧肢体',18,'#5ad8cf');label(812,40,'右侧肢体',18,'#feaf6b')
            label(1000,40,f"VMD {c['id']}  ·  {idx+1} / 6",18)
            im.paste(Image.fromarray(cv2.resize(clip[t],(288,512))[:,:,::-1]),(30,113))
            for x in [552,978]:
                for j in range(-4,5):d.line([(x-186,364+56*j),(x+186,364+56*j)],fill='#1d3043',width=1)
            label(34,90,'竖屏输入',19,'#9fb5cf')
            label(492,90,'VMD 基准',19,'#9fb5cf');label(923,90,'模型预测',19,'#9fb5cf')
            skeleton(d,g[i,t],[552,330]);skeleton(d,p[i,t],[978,330])
            label(32,665,f"帧 {c['start']+t}    /   {t/30:.2f} s")
            label(354,665,'片段平均关节误差',18,'#a4bdd3')
            label(534,665,f'{err[i].mean():.0f} mm',23)
            label(796,665,'当前帧平均关节误差',18,'#a4bdd3')
            label(1006,665,f'{err[i,t]:.0f} mm',23)
            if idx==0 and t==35:im.save(H/'preview.jpg',quality=95)
            pipe.stdin.write(im.tobytes())
    pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':
    import sys
    render(sys.argv[1],int(sys.argv[2]))

