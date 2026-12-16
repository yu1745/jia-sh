from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
H=Path(__file__).resolve().parent
load=lambda f:json.loads((H/(f+'.json')).read_text())
r=load('results')
mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ccd4e0','xtick.color':'#526277','ytick.color':'#33475b','font.size':10})
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
fig.subplots_adjust(top=.72,bottom=.18,wspace=.27,left=.075,right=.975)
fig.text(.04,.9,'纯 RGB 动作蒸馏   /   8 秒连续视频',fontsize=18,weight='bold',color='#162f48')
fig.text(.04,.82,'与冻结教师的余弦相似度，越高越好    ·    每 4 帧一个 32 维向量',color='#526277')
a,b=axs
c='#078777';g='#8399b2'
for j,(stage,hue) in enumerate([('warm',g),('long',c)]):
 log=load(stage)
 a.plot([v['step']+j*1600 for v in log],[v['train'][1] for v in log],label=['短片训练','8 秒训练'][j],color=hue,lw=2.2)
 a.plot([v['step']+j*1600 for v in log if 'dev' in v],[v['dev'][0] for v in log if 'dev' in v],color=hue,marker='o',ms=4,ls='--',alpha=.8)
a.axvline(1600,color='#c4ccd4',ls=':')
a.plot([],[],color='#4e6378',ls='--',label='各阶段监控集')
a.set_ylim(0,1.02);a.set_xlim(0,3700);a.legend(frameon=False,loc='lower right');a.set_xlabel('累计训练步数')
a.set_xticks(np.arange(0,3601,800))
ix=['full','full02','full04','full_unseen'];x=np.arange(len(ix))
for i,(k,l,col) in enumerate([('prior','上一轮',g),('long','纯 RGB',c)]):
 y=[r[j][k]['cosine'] for j in ix]
 b.bar(x+(i-.5)*.37,y,width=.37,label=l,color=col)
 for j,v in enumerate(y):b.text(j+(i-.5)*.37,v+.02,f'{v:.3f}',ha='center',fontsize=8)
b.set_xticks(x,['原测试集','外观 02','外观 04','新外观均值']);b.set_xlim(-.5,3.5);b.set_ylim(0,1.08);b.legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
b.set_xlabel('每组使用相同的 65 份留出动作')
for ax in axs:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.savefig(H/'compare.png',dpi=150)
