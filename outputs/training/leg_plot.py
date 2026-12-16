from render_real import font,o
import numpy as np
from PIL import Image,ImageDraw
z=np.loadtxt(o/'training/leg_ablation.csv',delimiter=',',skiprows=1)
im=Image.new('RGB',(1260,730),'#0d1828')
d=ImageDraw.Draw(im)
white='#eef6ff';gray='#a8bfd7';a='#64dfcd';b='#ffaf65'
def tx(x,y,s,c=white,n=22,bold=False,anchor='lm'):
    d.text((x,y),s,font=font(n,bold),fill=c,anchor=anchor)
tx(44,55,'同一段转身，遮住膝盖后预测有多大变化？',white,33,True)
tx(45,105,'前一支全身视频  /  00:53–00:59     ·     仅遮挡模型输入，保持人物、服装、镜头和动作相同',gray,20)
for x,c,s in [(760,a,'全身可见'),(962,b,'膝盖及以下遮挡')]:
    d.line((x,160,x+42,160),fill=c,width=5);tx(x+57,160,s,c,20,True)
for j,(k,title) in enumerate([(1,'X  前后位移  /  MMD'),(6,'Yaw  偏航角  /  °')]):
    y=160+242*j
    tx(45,y,title,white,22,True)
    lo,hi=np.min(z[:,[k,k+6]]),np.max(z[:,[k,k+6]])
    if j:lo,hi=-420,60
    else:lo,hi=np.floor(lo/5)*5,np.ceil(hi/5)*5
    def Y(v):return y+32+145*(hi-v)/(hi-lo)
    def X(t):return 119+(t-53)/6*1080
    for v in np.linspace(lo,hi,5):
        d.line((119,Y(v),1199,Y(v)),fill='#2c425a',width=1)
        tx(101,Y(v),f'{v:g}',gray,16,False,'rm')
    for s in range(53,60):
        tx(X(s),y+202,f'{s}s',gray,16,False,'mm')
    for col,c in [(k,a),(k+6,b)]:
        vals=z[:,col]
        if j:vals=vals-vals[0]
        d.line([(X(t),Y(v)) for t,v in zip(z[:,0],vals)],fill=c,width=4)
tx(45,682,'前后跨度  3.14 → 25.69 MMD     ·     参考帧  23 → 0     ·     偏航按各自首帧对齐，曲线均为预测值',gray,20)
im.save(o/'leg_ablation.png')
print(z[:,[1,6,7,12]].min(0),z[:,[1,6,7,12]].max(0))

