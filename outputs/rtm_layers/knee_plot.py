from knee_data import json,A,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#284358','axes.titleweight':'bold',
                     'text.color':'#19354a','xtick.color':'#425d71','ytick.color':'#425d71'})
fig,axes=plt.subplots(1,2,figsize=(11.6,4.4),dpi=140)
fig.subplots_adjust(left=.07,right=.97,top=.76,bottom=.22,wspace=.22)
fig.text(.04,.91,'VMD 合成验证集   /   深度预测',size=16,weight='bold')
for m,name,col in [('H','H   原卷积','#8B94A3'),('A','A   卷积 + 注意力','#CD7B2B'),('R','R   加正反序训练','#4875C1'),('S','S   再加静止约束','#008467')]:
    h=[json.loads((A/f'{m}{s}.json').read_text())['history'] for s in (203,517,941)]
    steps=[r['step'] for r in h[0]]
    for ax,k in zip(axes,['val','main']):
        y=np.array([[r[k] for r in group] for group in h])
        ax.plot(steps,y.mean(0),color=col,lw=2.2 if m=='S' else 1.65,label=name,marker='o',ms=3)
        if m=='S':ax.fill_between(steps,y.min(0),y.max(0),color=col,alpha=.12,lw=0)
for ax,title in zip(axes,['验证损失  ↓','深度平均绝对误差  /  mm  ↓']):
    ax.set_title(title,loc='left',pad=10)
    ax.set_xticks([200,800,1600,2400,3200]);ax.grid(axis='y',color='#dfe6ea');ax.tick_params(length=0,pad=6)
    ax.set_xlabel('训练步数')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.008))
fig.text(.96,.915,'每点为 3 个随机种子的均值，阴影为 S 组范围',ha='right',color='#425d71')
fig.savefig(A/'curves.png')
