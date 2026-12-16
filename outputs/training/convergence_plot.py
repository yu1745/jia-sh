"""Plot the measured fixed-set learning curves without interpolating between trials."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import numpy as np,csv
H=Path(__file__).parent
rows=list(csv.DictReader(open(H/'convergence.csv')))
im=Image.new('RGB',(1490,1020),'#eff4f7')
d=ImageDraw.Draw(im);navy='#142d43';gray='#536d80';colors=['#007c76','#365ec6','#bb5720']
def text(x,y,s,size=21,color=navy,bold=False,anchor='lm'):
    f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
    d.text((x,y),s,font=f,anchor=anchor,fill=color)
text(48,55,'全身动作训练  /  增加步数后，验证集改善了多少？',36,bold=True)
text(50,108,'同一批窗口、关闭数据增强和 Dropout 重新评估。每张图使用各自的纵轴刻度。',22,gray)
for i,s in enumerate(['训练集','验证 11.vmd','验证 15.vmd']):
    x=790+205*i;d.line((x,160,x+40,160),fill=colors[i],width=5);text(x+51,160,s,20,colors[i],True)
def plot(kind,attr,x,y,title):
    d.rounded_rectangle((x,y,x+681,y+342),14,fill='white')
    text(x+24,y+36,title,24,navy,True)
    rec=[r for r in rows if r['trial']==kind]
    a=np.array([[float(r[k+'_'+attr]) for r in rec] for k in ('train','val11','val15')])
    hi=a.max()*1.08
    xx=np.linspace(x+93,x+574,len(rec))
    def Y(v):return y+278-202*v/hi
    for v in np.linspace(0,hi,5):
        d.line((x+87,Y(v),x+583,Y(v)),fill='#dce6ea',width=2)
        text(x+75,Y(v),f'{v:.2f}',17,gray,False,'rm')
    for t,r in zip(xx,rec):text(t,y+308,r['step'],17,gray,False,'mm')
    for i,c in enumerate(colors):
        pts=list(zip(xx,Y(a[i])))
        d.line(pts,fill=c,width=4)
        for u,v in pts:d.ellipse((u-4,v-4,u+4,v+4),fill=c)
    last=-100
    for i in np.argsort(-a[:,-1]):
        ypos=max(last+23,Y(a[i,-1]))
        text(x+593,ypos,f'{a[i,-1]:.3f}',17,colors[i],True)
        last=ypos
plot('rotation','loss',45,197,'旋转分支   /   多任务 loss')
plot('rotation','error',762,197,'旋转分支   /   平均旋转误差（°）')
plot('depth','loss',45,564,'深度分支   /   深度 loss')
plot('depth','error',762,564,'深度分支   /   相对前后位移 MAE（MMD）')
text(50,950,'横轴为累计训练步数。续训从已保存的模型权重开始，重新初始化优化器。',21,gray)
text(50,987,'验证视频均为合成数据。11 号使用渲染裁剪框，15 号使用自动人体框。误差在窗口内计算，未使用后处理。',20,gray)
im.save(H.parent/'convergence.png')
