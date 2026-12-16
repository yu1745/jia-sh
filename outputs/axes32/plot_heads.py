from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
H=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':11})
data=json.loads((H/'ablation.json').read_text())
colors=['#8996aa','#2960bb','#00847c','#cc6919']
names=['原版 6k','原规模 50k','扩容 50k','视觉向量']
keys=['rotation_deg','depth_mm','norm_mae']
titles=['旋转角误差（°）','前后位移误差（毫米）','归一化三轴平均绝对误差']
def style(ax):
 ax.set_axisbelow(True);ax.grid(axis='y',color='#e5ebf1');ax.tick_params(length=0,pad=6)
fig,axes=plt.subplots(2,3,figsize=(14,7))
fig.subplots_adjust(top=.8,left=.075,right=.985,bottom=.15,hspace=.38,wspace=.25)
fig.text(.035,.925,'六轴解码器  /  留出动作测试',fontsize=20,weight='bold')
fig.text(.035,.865,'同一行内比较，越低越好。50k 为训练预算，使用验证集选出的权重。',fontsize=12,color='#526177')
for i,domain in enumerate(['video','vmd']):
 for j,k in enumerate(keys):
  ax=axes[i,j];style(ax)
  values=[r[domain][k] for r in data.values()]
  bars=ax.bar(np.arange(4),values,color=colors,width=.65)
  ax.bar_label(bars,fmt='%.3f' if j==2 else '%.2f',padding=3,fontsize=11)
  ax.set_ylim(0,1.23*max(values));ax.set_xticks(range(4),names,fontsize=10)
  if i==0:ax.set_title(titles[j],fontsize=13,pad=12)
  if not j:ax.set_ylabel(['渲染视频输入','VMD 向量输入'][i],fontsize=13,labelpad=9)
fig.text(.035,.037,'渲染视频取 65 支舞 × 3 种外观。VMD 直接输入取 65 支舞的 1,043 个窗口。位移相对每个 8 秒窗口起点计算。',color='#526177')
fig.savefig(H/'ablation.png',dpi=145)
plt.close(fig)
fig,axes=plt.subplots(3,3,figsize=(14,9))
fig.subplots_adjust(top=.845,left=.084,right=.975,bottom=.1,hspace=.4,wspace=.24)
fig.text(.04,.925,'训练与验证曲线  /  每 500 步评估一次',fontsize=19,weight='bold')
fig.text(.04,.88,'各行使用自己的验证集。实线为原始记录，圆点标记按旋转与归一化位移综合选出的权重。',color='#526177')
for i,(name,tag) in enumerate(zip(['long','large','visual'],['原规模 · VMD','扩容 · VMD','原规模 · 视觉向量'])):
 log=json.loads((H/name/'training.json').read_text())
 x=np.array([v['step'] for v in log['log']])/1000
 for j,k in enumerate(['loss','rotation_deg','depth_mm']):
  ax=axes[i,j];style(ax)
  y=np.array([v.get('dev',v)[k] if j else v['loss'] for v in log['log']])
  ax.plot(x,y,color=colors[i+1],lw=1.6)
  pick=np.where(x==log['best']/1000)[0][0];ax.scatter(x[pick],y[pick],s=55,facecolor=colors[i+1],edgecolor='white',zorder=4)
  if i==0:ax.set_title(['训练损失','验证旋转角误差（°）','验证深度误差（毫米）'][j],pad=10)
  if not j:ax.set_ylabel(tag,labelpad=8)
  if i==2:ax.set_xlabel('千步')
fig.savefig(H/'curves.png',dpi=140)
