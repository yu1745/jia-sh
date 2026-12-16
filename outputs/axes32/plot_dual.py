from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
import sys
D=Path(__file__).resolve().parent/('dual_fast' if '--fast-free' in sys.argv else 'dual')
r=json.loads((D/'metrics.json').read_text())
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':11})
fig,axs=plt.subplots(2,3,figsize=(14,7.5))
fig.subplots_adjust(top=.8,left=.062,right=.98,bottom=.14,hspace=.46,wspace=.25)
fig.text(.032,.92,'双通道中间表示  /  六轴误差',fontsize=20,weight='bold')
fig.text(.032,.862,'65 支留出舞蹈，每支 3 个渲染版本。各项越低越好。橙色和灰色使用双通道权重，仅在推理时干预自由特征。',fontsize=12,color='#516274')
for ax,key,title in zip(axs.flat,['rotation_deg','over90_pct','norm_mae','x_mm','y_mm','depth_mm'],['平均旋转角误差（°）','旋转误差超过 90° 的帧（%）','归一化三轴平均绝对误差','左右位移（毫米）','上下位移（毫米）','深度位移（毫米）']):
 a=[r[t]['video'][key] for t in ['single','dual','muted','shuffled']]
 bars=ax.bar(np.arange(4),a,color=['#3165ad','#008573','#c48135','#8f9db0'],width=.58)
 ax.bar_label(bars,fmt='%.4f' if key=='norm_mae' else '%.2f',padding=3,fontsize=10)
 ax.set_xticks(range(4),['单通道','双通道','置零','跨舞替换'])
 ax.set_ylim(0,1.24*max(a));ax.set_title(title,pad=10);ax.set_axisbelow(True);ax.grid(axis='y',color='#e5ebf1');ax.tick_params(length=0,pad=6)
fig.text(.032,.038,'每个窗口长 8 秒，位移以首帧为原点。按验证集综合误差选取权重，未采用长视频平滑与回中。',color='#516274')
fig.savefig(D/'comparison.png',dpi=138)
