from probe_eval import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(name):return list(csv.DictReader((L/(name+'.csv')).open(encoding='utf-8-sig')))
def visual():
 plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':10})
 fig,axs=plt.subplots(2,2,figsize=(14,8.6))
 fig.subplots_adjust(top=.805,left=.067,right=.971,bottom=.15,wspace=.16,hspace=.48)
 fig.text(.044,.925,'舞蹈视频表征  /  到哪一层还能读出朝向和移动？',fontsize=20,weight='bold')
 fig.text(.044,.864,'相同的时序预测头，65 支留出舞蹈、195 段合成视频。各点为三个随机种子的均值。',fontsize=11,color='#516274')
 by={(r['model'],r['layer']):r for r in read('summary')}
 colors=['#b55516','#1262ab']
 ks=['native','grid','map','pre','hidden','linear','token'];xs=np.arange(len(ks))
 ticks=['原始网格','原始网格\n加差分卷积','融合网格','时序前\n256 维','时序后\n256 维','线性投影\n32 维','动作 Token\n32 维']
 for ax,(key,title) in zip(axs.ravel(),[('yaw','偏航角平均误差（°） ↓'),('depth_mm','相对起点的深度误差（mm） ↓'),('hit_pct','明显前后移动命中率（%） ↑'),('f1','转身事件 F1（%） ↑')]):
  ax.axvspan(4,5,color='#e8eef5',alpha=.8)
  for j,n in enumerate(names):
   v=[float(by.get((n,k),{}).get(key,np.nan)) for k in ks]
   ax.plot(xs,v,'o-',color=colors[j],lw=2,ms=5,label=['ResNet','V-JEPA'][j])
   for x,y in zip(xs,v):
    if np.isfinite(y):
     other=float(by.get((names[1-j],ks[x]),{}).get(key,np.nan))
     above=(y>other if abs(y-other)>.01 else j==0)
     ax.annotate(f'{y:.1f}',(x,y),xytext=(0,8 if above else -16),textcoords='offset points',ha='center',color=colors[j],fontsize=9)
  ax.margins(x=.085,y=.25);ax.set_xticks(xs,ticks);ax.set_title(title,loc='left',pad=10,weight='bold')
  ax.grid(axis='y',color='#e4e9f1');ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.975,.956),ncol=2,frameon=False,fontsize=12)
 fig.text(.044,.045,'阴影标出已有的 256 → 32 维投影。前两项在同一原始网格上使用不同的读取层。所有位置均独立训练。',fontsize=10,color='#516274')
 fig.savefig(L/'stages.png',dpi=150)
 plt.close(fig)
if __name__=='__main__':visual()
def focus():
 by={(r['model'],r['layer']):r for r in read('summary')}
 sets=['token','adapt','fresh','hidden','map','axial','ordered']
 names=['固定动作 Token  ·  32 维','微调原投影  ·  32 维','新投影  ·  32 维','时序后  ·  256 维','融合网格  ·  直接展平','24 格注意力  ·  加权汇总','24 格注意力  ·  保留顺序']
 fig,axs=plt.subplots(1,3,figsize=(14,6.6))
 fig.subplots_adjust(top=.8,left=.212,right=.98,bottom=.18,wspace=.115)
 fig.text(.038,.92,'V-JEPA 2.1    /    如何从同一套视觉特征读出朝向和位移？',fontsize=18,weight='bold')
 fig.text(.038,.864,'65 支留出舞蹈，195 段渲染视频。每组训练 3 次，以平均值比较。',fontsize=11,color='#516274')
 colors=['#8294a8','#3d6cbb','#3d6cbb','#8294a8','#00856b','#ad6535','#ad6535']
 for j,(ax,key,title) in enumerate(zip(axs,['yaw','depth_mm','f1'],['偏航误差（°） ↓','深度误差（mm） ↓','转身 F1（%） ↑'])):
  v=[float(by['k6_space',k][key]) for k in sets]
  y=np.array([0,1,2,3,4.55,5.55,6.55])
  bars=ax.barh(y,v,height=.63,color=colors)
  ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=10)
  ax.set_yticks(y,names if not j else ['']*7)
  ax.set_title(title,pad=14,weight='bold');ax.set_xlim(0,max(v)*1.24);ax.invert_yaxis()
  ax.grid(axis='x',color='#e4e9f1');ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
  ax.axhline(3.75,color='#c5d1dd',lw=1,ls='--')
 fig.text(.038,.078,'上组比较时序网络输出的不同投影，下组比较融合网格的三种读取方法。',color='#516274',fontsize=10)
 fig.text(.038,.036,'偏航仅衡量水平朝向。转身事件按同向且中心时刻相差不超过 0.5 秒匹配。测试集无真人标注。',color='#516274',fontsize=10)
 fig.savefig(L/'focus.png',dpi=150)
 plt.close(fig)
if __name__=='__main__':focus()

