"""Draw training and development curves for the two fixed training stages."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
result=json.loads((root/'comparison.json').read_text())
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11})
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
fig.subplots_adjust(top=.71,bottom=.18,left=.07,right=.976,wspace=.21)
ink='#1b2c41'
fig.text(.032,.90,'C40 纯动作模型  /  规模与误差',size=18,weight='bold',color=ink)
fig.text(.032,.825,'每 125 步记录一次，虚线后加入额外视角与困难样本，两项指标均为越低越好',size=10,color='#536474')
for ax,(key,title) in zip(axs,[('train','训练集 · 加权标准化均方误差'),('dev','开发集 · 标准化平均绝对误差')]):
    ax.set_title(title,loc='left',size=12,color=ink,pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e1e9ee')
    ax.tick_params(length=0,pad=6,colors='#546474',labelsize=9)
    ax.spines[:].set_visible(False)
    ax.axvline(2125,ls='--',lw=1,c='#96a1ae')
    for s,color in zip('SML',['#677895','#078473','#d96523']):
        item=result[s]
        a=item['curve']['pre']+item['curve']['final']
        x=[i['step']+(2125 if j>=17 else 0) for j,i in enumerate(a)]
        y=[i[key] for i in a]
        ax.plot(x,y,color=color,lw=2,label=s+'  '+str(round(item['params']/1e4))+' 万')
        ax.scatter(x[-1],y[-1],s=22,color=color)
    ax.set_xticks([125,1000,2125,3000,3625])
    ax.set_xlabel('累计训练步数',fontsize=10,color=ink)
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,loc='upper right',bbox_to_anchor=(.99,.99),frameon=False,fontsize=10)
fig.savefig(root/'curves.png',dpi=115)
