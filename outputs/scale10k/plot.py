from pathlib import Path
import csv,re,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter,MaxNLocator
H=Path(__file__).resolve().parent
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bold=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#142c40'
fig,axs=plt.subplots(2,2,figsize=(13,8))
fig.subplots_adjust(left=.075,right=.955,bottom=.11,top=.79,wspace=.19,hspace=.41)
fig.text(.055,.923,'连续动作 Token   /   训练曲线',fontproperties=bold,fontsize=21,color=ink)
fig.text(.947,.929,'10,000 个训练窗口    ·    验证集 VMD 11',ha='right',fontproperties=font,fontsize=12,color='#53667a')
log=(H.parents[1]/'work/scale10k/train.log').read_text(encoding='utf-8-sig',errors='ignore')
for i,(k,title,col) in enumerate([('m26','2,567 万','#1366ae'),('m48','4,834 万','#de691f'),('m100','9,979 万','#008470')]):
    file=H/(k+'.csv')
    data=list(csv.DictReader(file.open())) if file.exists() else []
    color=col if data else '#99a6b0'
    fig.text(.055+i*.319,.862,'━',color=color,fontsize=20)
    end=int(data[-1]['step']) if data else 0
    status=f'验证至 {end:,} 步' if end else '等待训练'
    fig.text(.09+i*.319,.866,title+'参数    '+status,fontproperties=font,fontsize=12,color=color)
    if not end:continue
    for ax,key in zip(axs.flat,['depth_mm','joint_mm','xyz_mm','loss']):
        x,y=np.array([(int(v['step']),float(v[key])) for v in data]).T
        if key=='loss':
            pts=re.findall(r'^'+k+r' (\d+) ([\d.]+) ',log,re.M)
            if pts:x,y=np.array(pts,float).T
            ax.plot(x,y,color=col,lw=.8,alpha=.19)
            y=np.array([y[max(0,t-9):t+1].mean() for t in range(len(y))])
        ax.plot(x,y,color=col,lw=2.1,marker='o' if key!='loss' else None,ms=3.3)
        ax.scatter(x[-1],y[-1],s=45,c=col,edgecolors='white',zorder=5)
        ax.annotate(format(y[-1],'.2f' if key=='loss' else '.1f'),(x[-1],y[-1]),xytext=(6,4 if i else -2),textcoords='offset points',color=col,fontsize=10,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.83,pad=.8))
for ax,label in zip(axs.flat,['身体中心纵深误差  (mm)','局部关节误差  (mm)','中心 XYZ 平均绝对误差  (mm)','训练 Loss  ·  最近 10 次记录均值']):
    ax.set_title(label,fontproperties=bold,loc='left',pad=10,color=ink,fontsize=13)
    ax.set_xlim(0,33300);ax.set_xticks(np.arange(0,30001,5000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x):,}'))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.spines[:].set_visible(False);ax.grid(axis='y',color='#dfe6ed');ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6,colors='#546b7d',labelsize=9)
    ax.margins(y=.13)
fig.text(.055,.028,'横轴为训练步数。前三图为验证集原始误差，右下浅线为单批次损失。各曲线截止于实际记录。',fontproperties=font,color='#546b7d',fontsize=11)
fig.savefig(H/'curves.png',dpi=150)
fig.savefig(H.parents[1]/'work/scale10k/preview.png',dpi=75)
