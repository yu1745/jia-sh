from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import json,numpy as np
L=Path(__file__).resolve().parent/'hard'
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#284358','axes.titleweight':'bold',
                     'text.color':'#19354a','xtick.color':'#425d71','ytick.color':'#425d71'})
fig,axes=plt.subplots(1,3,figsize=(14.5,4.35),dpi=128)
fig.subplots_adjust(left=.05,right=.975,top=.75,bottom=.22,wspace=.26)
fig.text(.032,.91,'朝向分支长训   /   原有数据与新增多视角数据对照',size=16,weight='bold')
for m,label,col in [('base','仅旧数据','#b07742'),('hard','加入困难动作','#057976')]:
    for s in (941,203,517):
        log=json.loads((L/f'{m}{s}.json').read_text())
        h=log['history']
        for ax,k in zip(axes,['train','loss','hard_angle']):
            steps=[r['step'] for r in h if r[k]!=None]
            y=[r[k] for r in h if r[k]!=None]
            ax.plot(steps,y,color=col,lw=1.35,alpha=.78,label=label if s==941 else None)
            if k=='loss':ax.scatter(log['step'],log['best'],color=col,s=42,edgecolors='white',linewidth=.9,zorder=3)
for ax,title in zip(axes,['训练损失   /   每 500 步均值','验证损失   /   两套验证集等权','困难验证集   /   三维角误差（°）']):
    ax.set_title(title,loc='left',pad=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x/1000)}k' if x else '0'))
    ax.grid(axis='y',color='#dfe6ea');ax.tick_params(length=0,pad=6)
    ax.set_xlabel('续训步数')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.00))
fig.text(.97,.915,'每条线对应一次独立训练，圆点为保留的最佳权重',ha='right',color='#425d71')
fig.savefig(L/'validation.png')
