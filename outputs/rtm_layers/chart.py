"""Rebuild the four-arm experiment plot from the saved evaluations."""
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#122a43',
                     'xtick.color':'#475a6d','ytick.color':'#475a6d','axes.labelcolor':'#475a6d'})
colors=['#64748b','#d68b31','#477ed8','#00887c']
labels=['A  仅关键点','B  + SimCC 评分','C  + 关节嵌入','D  + 空间网格']
def rows(name):return list(csv.DictReader((H/name).open(encoding='utf-8-sig')))
def plot():
    m={(x['model'],x['group']):x for x in rows('summary.csv')}
    p={(x['model'],x['group']):x for x in rows('paired.csv') if x['metric']=='rot'}
    fig,ax=plt.subplots(1,2,figsize=(14,5.9),gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(left=.06,right=.956,top=.75,bottom=.22,wspace=.31)
    fig.text(.055,.907,'RTMPose 中间层对照实验',weight='bold',size=21)
    fig.text(.055,.831,'冻结视觉编码器    /    3 个随机种子    /    每次 1,200 步    /    测试集 65 支留出舞蹈',color='#475a6d',size=12)
    for i,k in enumerate('ABCD'):
        seq=[json.loads((H/f'{k}{s}.json').read_text())['history'] for s in (203,517,941)]
        v=np.array([[r['rot'] for r in z] for z in seq])
        a=ax[0];a.plot(np.arange(200,1201,200),v.mean(0),'-o',color=colors[i],label=labels[i],lw=2.3,ms=5)
    ax[0].set_title('开发集三维朝向误差（°）',loc='left',pad=12,weight='bold')
    ax[0].set_xticks(range(200,1201,200));ax[0].grid(axis='y',color='#dfe6ea')
    ax[0].set_xlabel('训练步数')
    ax[0].legend(frameon=False,loc='upper right',fontsize=10)
    a=ax[1];keys=['full','normal','side','bend','deep','crop']
    for i,k in enumerate(keys):
        x=p['D',k];u,l,h=[float(x[f]) for f in ('diff','lo','hi')]
        c=colors[3] if h<0 else colors[0]
        a.plot([l,h],[i,i],color=c,lw=2.4)
        a.plot(u,i,'o',color=c,ms=7)
        a.text(1.015,i,f'{u:+.2f}°',ha='left',va='center',color=c,transform=a.get_yaxis_transform(),weight='bold')
    a.axvline(0,color='#687c8b',ls='--',lw=1);a.grid(axis='x',color='#dfe6ea')
    a.set_yticks(range(len(keys)),['全身总体','正面常态','侧身','俯身 ≥30°','深俯身 ≥45°','下肢裁切'])
    a.invert_yaxis();a.set_ylim(len(keys)-.5,-.5)
    a.set_title('测试集三维朝向误差差值（D 减 A）',loc='left',pad=12,weight='bold')
    a.set_xlabel('负值表示 D 组误差更低（°）')
    for a in ax:a.tick_params(length=0,pad=8)
    fig.text(.055,.044,'横线为按舞蹈配对重采样的 95% 区间。各姿态分组可以重叠。真人片段无逐帧真值，未计入图中。',size=10,color='#536981')
    fig.savefig(H/'comparison.png',dpi=150)
if __name__=='__main__':plot()
