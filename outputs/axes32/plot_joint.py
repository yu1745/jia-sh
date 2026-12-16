from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
D=Path(__file__).resolve().parent/'joint'
r=json.loads((D/'results.json').read_text())
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':11})
fig,axs=plt.subplots(2,3,figsize=(13.8,7.4))
fig.subplots_adjust(top=.8,left=.062,right=.98,bottom=.14,hspace=.44,wspace=.24)
fig.text(.032,.92,'纯 RGB 视频  /  六轴误差对比',fontsize=20,weight='bold')
fig.text(.032,.862,'同一批 65 支留出舞蹈，每支 3 个渲染版本。各项越低越好。',fontsize=12,color='#516274')
for ax,key,title in zip(axs.flat,['rotation_deg','over90_pct','norm_mae','x_mm','y_mm','depth_mm'],['平均旋转角误差（°）','旋转误差超过 90° 的帧（%）','归一化三轴平均绝对误差','左右位移（毫米）','上下位移（毫米）','深度位移（毫米）']):
 a=[r[t]['video'][key] for t in ['large','mixed','joint']]
 bars=ax.bar(np.arange(3),a,color=['#8594a8','#2360ae','#008573'],width=.58)
 ax.bar_label(bars,fmt='%.4f' if key=='norm_mae' else '%.2f',padding=3)
 ax.set_xticks(range(3),['上轮扩容','混合解码','端到端'])
 ax.set_ylim(0,1.24*max(a));ax.set_title(title,pad=10);ax.set_axisbelow(True);ax.grid(axis='y',color='#e5ebf1');ax.tick_params(length=0,pad=6)
fig.text(.032,.038,'每个窗口长 8 秒，位移以首帧为原点。按验证集综合误差选取权重，未采用长视频平滑与回中。',color='#516274')
fig.savefig(D/'comparison.png',dpi=138)
