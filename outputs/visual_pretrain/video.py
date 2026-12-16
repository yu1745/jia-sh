from report import *
import subprocess,cv2,json
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
W=H.parents[1]/'work'
jobs=json.loads((H/'second.json').read_text())[16:48]
@lru_cache(None)
def font(n,bold=False):return ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if bold else 'msyh.ttc'),n)
def clip(folder,c):
    a=cv2.imread(str(W/folder/(str(c['seed'])+'.png')))
    return a.reshape(10,256,10,144,3).transpose(0,2,1,3,4).reshape(100,256,144,3)
def skeleton(d,x,j,ghost=False):
    uv=j@np.array([[.91,-.071],[0,-.985],[.415,.155]])*173+[x,320]
    for a,b in [(0,3),(3,4),(4,5),(4,6),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
        c='#55ded3' if a in [5,7,11,13] and b not in (6,12) else '#ffa76a' if a in [6,8,12,14] else '#d3e2f5'
        d.line([tuple(uv[a]),tuple(uv[b])],fill='#536780' if ghost else c,width=3 if ghost else 5)
    for k,(u,v) in enumerate(uv):
        if k in [1,2]:continue
        r=10 if k==0 else 3
        d.ellipse((u-r,v-r,u+r,v+r),fill='#536780' if ghost else '#edf6fe')
def main():
    tags=['warm','masked','contrast','joint']
    data=[np.load(H/f'{tag}551.npz') for tag in tags]
    gt=data[0]['gt']
    pred=np.stack([m['alt'] for m in data])
    e=norm(pred-gt).mean(-1)*1000
    pipe=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1680x704','-r','30','-i','-','-c:v','h264_nvenc','-preset','p5','-rc','constqp','-qp','16','-pix_fmt','yuv420p','-movflags','+faststart',str(H/'compare.mp4')],stdin=subprocess.PIPE)
    # Choose typical, easy and hard clips by mean error across all four methods.
    for group in [0,16]:
        ranks=np.argsort(e[:,group:group+16].mean((0,2)))+group
        for i in ranks[[7,0,15]]:
            c=jobs[i];a,b=clip('portrait_gpu',c),clip('pretrain',c)
            for t in range(100):
                im=Image.new('RGB',(1680,704),'#0c1827');d=ImageDraw.Draw(im)
                def label(x,y,s,size=20,col='#e9f4ff',anchor='lm',bold=False):
                    d.text((x,y),s,font=font(size,bold),fill=col,anchor=anchor)
                label(32,44,'视觉预训练    /    跨外观动作重建',29,bold=True)
                label(1080,44,'左侧肢体',18,'#55ded3');label(1195,44,'右侧肢体',18,'#ffa76a')
                label(1320,44,'灰色为 VMD 基准',18,'#92aac6')
                d.line((32,84,1648,84),fill='#30415a')
                for k,frame in enumerate([a[t],b[t]]):
                    x=32+k*215
                    label(x+101,123,['原外观','换装输入'][k],21,anchor='mm')
                    im.paste(Image.fromarray(cv2.resize(frame,(207,368))[:,:,::-1]),(x,162))
                for k,tag in enumerate(['二维关节预训练','时空掩码','跨外观对比','掩码＋对比']):
                    x=620+290*k
                    label(x,123,tag,22,anchor='mm',bold=True)
                    for y in range(170,532,60):d.line((x-135,y,x+135,y),fill='#1d3043')
                    skeleton(d,x,gt[i,t],True);skeleton(d,x,pred[k,i,t])
                    label(x,568,f'{e[k,i,t]:.0f} mm',23,anchor='mm')
                    label(x,605,f'片段平均  {e[k,i].mean():.0f} mm',17,'#a4bdd3','mm')
                label(32,569,f"VMD {c['id']}  /  帧 {c['start']+t}  /  {t/30:.2f} s")
                label(32,605,'同一动作与机位，右图为模型输入',17,'#a4bdd3')
                d.line((32,635,1648,635),fill='#30415a')
                label(32,667,'每帧比较 17 个关节的平均三维距离，骨架跟随身体中心。',18,'#a4bdd3')
                d.rectangle((1090,664,1648,670),fill='#2b3c55')
                d.rectangle((1090,664,1090+558*t/99,670),fill='#55ded3')
                if i==ranks[7] and group==0 and t==35:im.save(H/'preview.jpg',quality=95)
                pipe.stdin.write(im.tobytes())
    pipe.stdin.close();assert pipe.wait()==0
if __name__=='__main__':main()
