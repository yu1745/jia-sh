from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
H=Path(__file__).resolve().parent
r=json.loads((H/'results.json').read_text())['results']
log=json.loads((H/'curve.json').read_text())
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ccd4e0','xtick.color':'#526277','ytick.color':'#33475b','font.size':10})
fig,axs=plt.subplots(1,2,figsize=(11.5,4.4))
fig.subplots_adjust(top=.72,bottom=.18,wspace=.31,left=.075,right=.975)
fig.text(.04,.9,'RGB 视频蒸馏   /   连续动作向量',fontsize=18,weight='bold',color='#162f48')
fig.text(.04,.82,'与冻结教师的余弦相似度，越高越好    ·    每 4 帧一个 32 维向量',color='#526277')
a,b=axs
c='#078777';g='#8399b2'
a.plot([v['step'] for v in log],[v['train'][1] for v in log],label='训练',color=g)
a.plot([v['step'] for v in log if 'dev' in v],[v['dev'][0] for v in log if 'dev' in v],label='验证',color=c,marker='o',ms=4)
a.set_ylim(.3,.9);a.set_xlim(0,2450);a.legend(frameon=False,loc='lower right');a.set_xlabel('训练步数')
a.set_xticks(np.arange(0,2401,400))
ix=['01','07','08','02','04']
x=np.arange(len(ix))
b.axvspan(2.5,4.5,color='#eff6fa')
for i,(k,l,col) in enumerate([('via_pose','经骨架',g),('student','直接蒸馏',c)]):
 y=[r[j][k]['cosine'] for j in ix]
 b.bar(x+(i-.5)*.37,y,width=.37,label=l,color=col)
 for j,v in enumerate(y):b.text(j+(i-.5)*.37,v+.02,f'{v:.2f}',ha='center',fontsize=8)
b.set_xticks(x,ix);b.set_xlim(-.5,4.5);b.set_ylim(0,1.08);b.legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
b.set_xlabel('训练见过的外观                  新外观            ')
for ax in axs:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(H/'distillation.png',dpi=150)
