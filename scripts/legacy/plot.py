from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'text.color':'#19354a','ytick.color':'#486479','xtick.color':'#486479'})
fig,axes=plt.subplots(6,3,figsize=(14,9),layout='constrained',sharex='col')
fig.suptitle('舞蹈六轴曲线    /    首帧相对位移（MMD 单位）与连续角度（°）',fontsize=17)
for j,num in enumerate([1,3,12]):
 a=np.load(f'labels/{num}.npz')
 t=a['time_s']
 axes[0,j].set_title(f'{num}.vmd    ·    {len(t):,} 帧',fontsize=13,pad=12)
 for i,(name,v) in enumerate(zip(['X 左右','Y 上下','Z 前后','俯仰','偏航','侧倾'],np.c_[a['position'],a['angles_deg']].T)):
    ax=axes[i,j]
    ax.spines[:].set_visible(False)
    ax.set_facecolor('#f3f7fa')
    ax.axhline(0,color='#bccbd3',lw=.8)
    ax.plot(t,v,color='#007f81' if i<3 else '#ac5022',lw=.85)
    ax.set_xlim(0,t[-1])
    if not j: ax.set_ylabel(name,rotation=0,labelpad=32,va='center')
    if i==5: ax.set_xlabel('时间（秒）')
fig.savefig('preview.png',dpi=120)
