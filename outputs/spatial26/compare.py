from pathlib import Path
import numpy as np,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
H=Path(__file__).resolve().parent
def read(p):
    rows=list(csv.DictReader(p.open()))
    return {int(r['step']):{k:float(v) for k,v in r.items()} for r in rows if int(r['step'])<=10000}
a,b=read(H.parent/'scale10k/m26.csv'),read(H/'spatial26.csv')
steps=sorted(a.keys()&b.keys())
assert all(a[i]['lr']==b[i]['lr'] for i in steps)
cols=['joint_mm','depth_mm','xyz_mm','token_mae','horizontal_mm','vertical_mm','velocity_mae','depth_abs_mm','score']
rows=[]
for k in cols:
    for s in steps:
        x=a[s][k];y=b[s][k]
        rows.append([s,k,x,y,y-x,(y/x-1)*100])
    recent=[s for s in steps if s>=1000][-5:]
    if recent:
        x,y=[np.mean([v[s][k] for s in recent]) for v in [a,b]]
        rows.append(['last_'+str(len(recent)),k,x,y,y-x,(y/x-1)*100])
    print(k,np.round(rows[-1][2:],4))
with (H/'compare.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('step metric old new delta percent'.split());w.writerows(rows)
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#162c40'
fig,axs=plt.subplots(2,2,figsize=(12,7.8))
fig.subplots_adjust(left=.085,right=.968,top=.81,bottom=.115,wspace=.2,hspace=.43)
fig.text(.055,.932,'连续动作 Token    /    同步数验证对比',fontproperties=bold,fontsize=20,color=ink)
fig.text(.055,.875,'固定训练集、抽样顺序和学习率计划    ·    验证 VMD 11    ·    数值越低越好',fontproperties=font,fontsize=11,color='#42586b')
for i,(c,t) in enumerate([('#556a80','旧时序模型 · 2,567 万'),('#007d6c','新时空模型 · 2,555 万')]):
    fig.text(.592+i*.206,.93,'━',color=c,fontsize=19)
    fig.text(.625+i*.206,.934,t,fontproperties=font,fontsize=11,color=c)
for ax,k,title in zip(axs.flat,cols,['局部关节误差 (mm)','身体中心纵深误差 (mm)','中心 XYZ 平均绝对误差 (mm)','姿态 Token 平均绝对误差']):
    ax.set_title(title,loc='left',fontproperties=bold,fontsize=13,color=ink,pad=12)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e0e6ea')
    ax.tick_params(length=0,labelsize=9,colors='#546679',pad=6)
    ax.spines[:].set_visible(False)
    ax.set_xlim(0,steps[-1]);ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    for j,(d,c) in enumerate([(a,'#556a80'),(b,'#007d6c')]):
        v=np.array([d[t][k] for t in steps])
        ax.plot(steps,v,color=c,lw=2,marker='o',ms=4,clip_on=False)
        val=f'{v[-1]:.4f}' if k=='token_mae' else f'{v[-1]:.2f}'
        ax.text(.98,.94-j*.115,('旧  ' if not j else '新  ')+val,fontproperties=bold,ha='right',va='top',color=c,transform=ax.transAxes,fontsize=11)
fig.text(.085,.028,f'横轴为主训练步数，曲线截至第 {steps[-1]:,} 步。验证集有 16 个片段，采用单个随机种子 551。',fontproperties=font,fontsize=10,color='#536a80')
fig.savefig(H/'compare.png',dpi=150)
fig.savefig(H.parents[1]/'work/spatial26/curve_preview.png',dpi=76)

