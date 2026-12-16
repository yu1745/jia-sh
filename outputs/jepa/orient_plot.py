from pathlib import Path
import numpy as np,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent/'orient'
seeds=[203,517,941]
short=['空间与时序卷积','空间卷积','交叉注意力','空间自注意力＋交叉注意力']
def read(tag):
 return [{k:(v if k in ['model','split','view'] else float(v)) for k,v in r.items()} for r in csv.DictReader((O/(tag+'.csv')).open(encoding='utf-8-sig'))]
def j(f):return json.loads((O/(f+'.json')).read_text())
def plot():
 sums=read('summary');ss=read('seeds');choice=j('selection')['best']
 col=['#2464a4','#a86a27','#00816d','#8152a6']
 plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':10})
 fig,axs=plt.subplots(2,2,figsize=(13,8))
 fig.subplots_adjust(left=.072,right=.954,top=.772,bottom=.145,hspace=.46,wspace=.25)
 fig.text(.045,.92,'V-JEPA 2.1    /    舞蹈朝向预测头对照',fontsize=20,weight='bold')
 for i,k in enumerate('ABCD'):
  fig.text([.046,.28,.466,.664][i],.848,k+'   '+short[i],color=col[i],fontsize=12,weight='bold')
 for ax,title in zip(axs.ravel(),['监控集三维旋转误差（°） ↓','留出动作三维旋转误差（°） ↓','留出动作各轴误差（°） ↓','转身事件 F1（%） ↑']):
  ax.set_title(title,loc='left',pad=11,weight='bold',fontsize=12)
  ax.grid(axis='y',color='#e5ebf1');ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
 for i,k in enumerate('ABCD'):
  curves=np.array([[r['interior'] for r in j(k+str(s))['history']] for s in seeds])
  axs[0,0].plot(np.arange(250,1501,250),curves.mean(0),'.-',ms=8,color=col[i],lw=2)
 axs[0,0].set_xticks(range(250,1501,250));axs[0,0].set_xlabel('训练步数')
 for ax,field in [(axs[0,1],'rot'),(axs[1,1],'f1')]:
  vals=[r[field] for r in sums]
  allvals=[r[field] for r in ss];lo=min(allvals);hi=max(allvals);span=max(.4,hi-lo)
  for i,k in enumerate('ABCD'):
   z=[r[field] for r in ss if r['model']==k]
   ax.scatter(i+np.array([-.09,0,.09]),z,color=col[i],alpha=.5,s=35)
   ax.plot([i-.25,i+.25],[vals[i]]*2,color=col[i],lw=3)
   ax.text(i,max(z)+span*.075,f'{vals[i]:.2f}',ha='center',color=col[i],weight='bold')
  ax.set_xticks(range(4),list('ABCD'));ax.set_xlim(-.48,3.48);ax.set_ylim(lo-.12*span,hi+.27*span)
 ax=axs[1,0];x=np.arange(3)
 for i,r in enumerate(sums):
  bar=ax.bar(x+(i-1.5)*.216,[r[f] for f in ('yaw','pitch','roll')],width=.198,color=col[i])
  ax.bar_label(bar,fmt='%.1f',padding=3,fontsize=8)
 ax.set_xticks(x,['偏航','俯仰','横滚']);ax.set_ylim(bottom=0,top=ax.get_ylim()[1]*1.17)
 fig.text(.046,.044,f'按监控集预选 {choice}。角度统计排除首秒，转身事件按完整 8 秒计算。右侧每个点为一次训练，短线为三个种子的平均值。',color='#516274',fontsize=10)
 fig.savefig(O/'compare.png',dpi=155);plt.close(fig)
if __name__=='__main__':plot()
