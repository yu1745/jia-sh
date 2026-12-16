from large_plan import L,H,json,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#284358','axes.titleweight':'bold',
                     'text.color':'#19354a','xtick.color':'#425d71','ytick.color':'#425d71'})
fig,axes=plt.subplots(1,3,figsize=(15.4,4.7),dpi=125)
fig.subplots_adjust(left=.045,right=.975,top=.76,bottom=.30,wspace=.23)
fig.text(.04,.91,'20,000 个 VMD 动作窗口   /   验证集',size=16,weight='bold')
q=np.mean([json.loads((L/f'Q{s}.json').read_text())['best'] for s in (203,517,941)])
for ax,ms,names,past,title in zip(axes,[['same','mix','cont'],['O','Q','R','J'],['Qhard','Qlong']],
        [['新数据从头训练','增加旧样本占比','按原比例续训'],['O  联合修正','Q  直接预测','R  修正朝向','J  关节注意力'],['增加困难动作','按原比例续训']],
        [.487207,11.3597,q],['S 组深度损失   ↓','三维朝向平均角误差  /  °   ↓','继续训练 Q 组  /  °   ↓']):
    ax.axhline(past,color='#8B94A3',ls='--',lw=1.5,label='上一轮基准' if ax!=axes[2] else 'Q 组检查点')
    for m,label,col in zip(ms,names,['#CD7B2B','#4875C1','#008467','#923F7D']):
        hist=[json.loads((L/f'{m}{s}.json').read_text())['history'] for s in (203,517,941)]
        steps=[r['step'] for r in hist[0]]
        y=np.array([[r['val'] for r in group] for group in hist])
        ax.plot(steps,y.mean(0),color=col,lw=1.7,label=label)
    ax.set_title(title,loc='left',pad=10)
    ax.set_xticks(np.linspace(0,steps[-1],5,dtype=int));ax.grid(axis='y',color='#dfe6ea');ax.tick_params(length=0,pad=6)
    ax.set_xlabel('本轮训练步数')
    ax.legend(loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.26),fontsize=9)
fig.text(.97,.915,'每 200 步验证一次，曲线为三个随机种子的均值',ha='right',color='#425d71')
fig.savefig(L/'validation.png')
