from evaluate import sample,clips,A,W,rgb,cv2,np,subprocess,csvsave
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(maxsize=32)
def face(size,bold=False): return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
def write(g,xy,t,n=19,c='#162e44',b=False,anchor='lt'):
    g.text(xy,t,fill=c,font=face(n,b),anchor=anchor)
def base(i,d):
    im=Image.new('RGB',(1280,580),'#f4f7fa')
    g=ImageDraw.Draw(im); isreal=i in clips
    title=(('真人  03:38 – 03:46' if clips[i]==8 else '真人  08:27 – 08:35') if isreal else '合成动作  '+str(i))
    write(g,(32,24),title,25,b=True)
    write(g,(32,72),'RGB  ·  白点为髋部采样区',15)
    write(g,(254,72),'DA3  ·  亮近暗远',15)
    write(g,(521,32),'相对首帧的前后位移  /  cm      正值靠近镜头',20,b=True)
    traces=[('raw','髋部原始值','#c85a31'),('bg','背景校正','#217e9a'),('v','V-JEPA','#6f55ba')]
    traces+=[('B','背景自身','#7c8990')] if isreal else [('gt','骨架真值','#102938')]
    lines=[(key,(d['B'][0]-d['B'] if key=='B' else d[key])*100,c) for key,title,c in traces]
    ybound=max(20,np.ceil(max(abs(y).max() for k,y,c in lines)/20)*20)
    for n,(k,title,c) in enumerate(traces):
        x=523+174*n;g.line((x,83,x+23,83),fill=c,width=4);write(g,(x+34,73),title,17,c,True)
    g.rectangle((565,114,1245,454),fill='white')
    for j in range(5):
        y=114+j*85; g.line((565,y,1245,y),fill=('#bcc9d0' if j==2 else '#dde6ed'))
        write(g,(551,y),str(int(ybound*(2-j)/2)),16,anchor='rm')
    for j in range(9):write(g,(565+85*j,465),str(j)+(' s' if j==8 else ''),16,anchor='mt')
    for key,y,c in lines:
        pts=[(565+85*j/30,284-170*v/ybound) for j,v in enumerate(y)]
        g.line(pts,fill=c,width=3)
    write(g,(32,511),'真人缺少标定，按垂直视场角 50° 示意。曲线一致性不能验证准确率。' if isreal else '使用渲染相机视场角。DA3 读取衣物表面，骨架真值取参考点。',18)
    write(g,(32,545),'每段色标固定。V-JEPA 为原六轴模型，真人采用原长片滑窗结果。',15,'#506777')
    return np.asarray(im).copy()
def main():
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x580','-r','30','-i','-','-an','-vcodec','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(A/'comparison.mp4')],stdin=subprocess.PIPE)
    posters=[];rows=[]
    for i,idx in zip([10196,10303,*clips],[120,120,96,98]):
        d=sample(i);f=rgb(i)
        z=np.load(W/f'{i}_depth.npy',mmap_mode='r')
        lo,hi=np.percentile(z[::3,::4,::4],[1,99])
        bg=base(i,d)
        for t in range(240):
            a=bg.copy()
            a[101:479,32:242]=cv2.resize(f[t],(210,378))
            a[101:479,254:464]=cv2.applyColorMap(((hi-z[t])/(hi-lo)*255).clip(0,255).astype('uint8'),cv2.COLORMAP_INFERNO)[:,:,::-1]
            x,y=np.rint(d['hip'][t]).astype(int)
            for u in [32,254]:
                cv2.circle(a,(x+u,y+101),5,(0,0,0),2)
                cv2.circle(a,(x+u,y+101),4,(255,255,255),2)
            v=565+round(t*85/30)
            cv2.line(a,(v,114),(v,454),(20,42,61),1)
            cv2.putText(a,f'{t/30:.2f} s',(1120,47),cv2.FONT_HERSHEY_DUPLEX,.72,(21,46,68),1,cv2.LINE_AA)
            if t==idx:posters.append(cv2.resize(a,(960,435),interpolation=cv2.INTER_AREA))
            proc.stdin.write(a.tobytes())
            rows.append(dict(clip=i,frame=t,t=t/30,**{k:d[k][t] if k!='gt' or i not in clips else '' for k in ['gt','raw','bg','v','B','Z','conf']}))
    proc.stdin.close();assert proc.wait()==0
    Image.fromarray(np.vstack(posters)).save(A/'examples.jpg',quality=94)
    csvsave('examples.csv',rows)
if __name__=='__main__':main()
