from audit_scores import g,plan,score,reference,dest,np,block
from restart_rgb import Renderer,recipes
from PIL import Image,ImageDraw,ImageFont
import json
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
def label(im,lines):
 panel=Image.new('RGB',(im.width,im.height+30*len(lines)),'#17202b')
 panel.paste(im,(0,0))
 d=ImageDraw.Draw(panel)
 for i,line in enumerate(lines):d.text((9,im.height+30*i+2),line,font=font,fill='white')
 return panel
def grid(rows):
 w,h=rows[0][0].size
 page=Image.new('RGB',(w*len(rows[0]),h*len(rows)))
 for i,row in enumerate(rows):
  for j,im in enumerate(row):page.paste(im,(j*w,i*h))
 return page
ren=Renderer(indoor=False)
r,L,ref=reference('01')
base=dict(recipes[1238],aim=.88,fov=41.,tint=16777215,wear='01',theta=np.pi/2,distance=3.,offset=0.,height=.95,black=False,pants=0.,sleeve=0.)
a=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))
a[:,:]=a[0]
arr=[]
for cm in [0,1.5,5.8,15.3,24.8,39.8]:
 b=a.copy();b[:,11]=-cm/10.5
 if cm==0:b[:,53]=b[:,80]=0
 arr.append(b)
buf=np.concatenate(arr*2)
rgb=ren.render(base,data=buf)
w,f=score('01',buf)
panels=[]
for j,title in enumerate(['骨盆原高 · 原脚距','降 1.5 cm · 加宽脚距','旧零点 · 降 5.8 cm','旧 0.5 · 降 15.3 cm','旧 1.0 · 降 24.8 cm','新增 1.0 · 降 39.8 cm']):
 panels.append(label(Image.fromarray(rgb[20*j]),[title,f'膝屈 {f[j,0,8]:.1f}°   候选 {w[j,1]:.2f}']))
grid([panels]).save(dest/'neutral.jpg',quality=94)
print(f[::1,0,8][:6],w[:6,1])
# Replay the original camera of the largest source / candidate discrepancy.
z=np.load(dest/'labels.npz')
y=z['controls'];p=z['candidate'];jobs=plan()
rows=[];selected=[]
for k,name in enumerate(['扭胯','下蹲','摆臂','弯腰']):
 ids=np.flatnonzero(np.isin(z['splits'],['train','extra_train']))
 idx=ids[abs(y[ids,k]-p[ids,k]).argmax()]
 if idx<len(jobs):
  c=jobs[idx];data=g.motion(c)
  cfg=dict(base,wear=c['body'],theta=c['theta'],distance=3.45)
  cfg.update(c.get('style',{}))
 else:
  cfg,data,_=block((idx-len(jobs))//12);data=data.reshape(12,20,87)[idx%12]
 rgb=ren.render(cfg,data=np.tile(data,(12,1)))
 frames=[0,4,8,12,16,19]
 row=[label(Image.fromarray(rgb[t]),[text]) for t,text in zip(frames,[f'{name} · 样本 {idx}',f'旧标签 {y[idx,k]:.3f}',f'候选 {p[idx,k]:.3f}', '第 13 帧','第 17 帧','第 20 帧'])]
 rows.append(row);selected.append(int(idx))
grid(rows).resize((1008,1242)).save(dest/'differences.jpg',quality=92)
print(selected)
ren.close()
