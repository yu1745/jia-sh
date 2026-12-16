from pathlib import Path
import numpy as np,csv,json,sys,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
H=Path(__file__).resolve().parent
def read(name):return json.loads((H/(name+'.json')).read_text())
def csvrows(name):return list(csv.DictReader((H/(name+'.csv')).open()))
def write(name,items):
 with (H/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
  w.writeheader();w.writerows(items)
def get_chain(name):
 out=[]
 while name!='old':
  ck=torch.load(H/(name+'.pt'),map_location='cpu',weights_only=True)
  c=ck['config']
  out.append(dict(run=name,checkpoint=ck['step'],**c))
  name=c['init']
 return out[::-1]
name=sys.argv[1] if len(sys.argv)>1 else read('selected')['name']
chain=get_chain(name)
write('lineage',chain)
base=read('m26_clean')
series=[dict(cumulative=0,run='m26',step=0,**base)]
t=0
for c in chain:
 for row in csvrows(c['run']):
  if not row['score'] or int(row['step'])>c['checkpoint']:continue
  series.append(dict(cumulative=t+int(row['step']),run=c['run'],**row))
 t+=c['checkpoint']
write('curve',series)
ab=[]
for f in sorted(H.glob('*.csv')):
 if f.stem in ('curve','lineage','runs','comparison') or not (H/(f.stem+'.pt')).exists():continue
 rows=csvrows(f.stem)
 pts=[r for r in rows if r.get('score')]
 if not pts:continue
 r=min(pts,key=lambda r:float(r['score']))
 ab.append(dict(last_step=rows[-1]['step'],**r))
write('runs',ab)
print('lineage',[(r['run'],r['checkpoint']) for r in chain],t)
print('recorded steps',sum(int(r['last_step']) for r in ab))
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#182C42';muted='#465971';green='#00776D';red='#BC6335'
def label(fig,x,y,s,size=11,b=False,color=ink,**kw):
 fig.text(x,y,s,fontsize=size,fontproperties=bold if b else font,color=color,**kw)
fig,axes=plt.subplots(2,2,figsize=(13.4,8.5))
fig.patch.set_facecolor('#f9fafc')
fig.subplots_adjust(left=.077,right=.94,top=.794,bottom=.132,wspace=.31,hspace=.57)
label(fig,.058,.923,'连续动作 Token   /   未见舞蹈验证曲线',21,True)
label(fig,.058,.873,'69 份 VMD · 248 个固定片段 · 单次 RGB 推理 · 误差越低越好',12,False,muted)
label(fig,.936,.915,'RTX 5070     /     9∶16     /     30 fps',11,True,green,ha='right')
for ax,(key,title,fmt) in zip(axes.flat,[('loss','验证 loss','.4f'),('token_mae','动作 Token MAE','.4f'),('joint_mm','局部关节误差  (mm)','.2f'),('depth_mm','身体中心深度 MAE  (mm)','.2f')]):
 x=np.array([r['cumulative']/10000 for r in series])
 y=np.array([float(r[key]) for r in series])
 ax.set_facecolor('#f9fafc')
 ax.grid(axis='y',color='#dce4ec',lw=.8);ax.set_axisbelow(True)
 ax.set_title(title,loc='left',fontproperties=bold,color=ink,fontsize=13,pad=12)
 ax.set_title(f'{y[0]:{fmt}} → {y[-1]:{fmt}}    {(y[-1]/y[0]-1)*100:.1f}%',loc='right',fontsize=11,color=green,pad=12)
 ax.plot(x,y,color=green,lw=2,marker='o',ms=2.3)
 ax.scatter(x[[0,-1]],y[[0,-1]],c=[red,green],s=42,zorder=3)
 ax.set_xlim(-.35,x[-1]+.5);ax.margins(y=.1)
 ax.yaxis.set_major_locator(MaxNLocator(5));ax.xaxis.set_major_locator(MaxNLocator(7))
 for edge in ax.spines.values():edge.set_visible(False)
 ax.tick_params(colors=muted,length=0,pad=5)
label(fig,.5,.061,'沿入选权重累计追加的训练步数（万步）',11,True,ha='center')
label(fig,.5,.023,'横轴从旧模型 30,000 步权重起算。训练阶段间有数据和架构变化，未计入其他对照分支。',10,False,muted,ha='center')
fig.savefig(H/'curves.png',dpi=145)
plt.close(fig)
if (H/'results.json').exists():
 report=read('results')
 write('comparison',[dict(split=role,condition=condition,model=run,**m) for role,ds in report['results'].items() for condition,checks in ds.items() for run,m in checks.items()])
