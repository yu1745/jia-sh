from pathlib import Path
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
plt.rcParams['axes.unicode_minus']=False
base=Path(__file__).resolve().parents[2]/'artifacts/action_query'
dest=base/'unified8'
f=np.load(dest/'test.npz')
results={}
for k in ['old','new']:
 e=abs(f[k]-f['y'])
 results[k]=dict(mae=e.mean((0,1)).tolist(),by_motion={})
 for task in ['hold','pulse','turn','step','mixed']:
  ix=np.array(['hold','pulse','turn','step','mixed','mixed','turn','pulse']*4)==task
  results[k]['by_motion'][task]=float(e[ix,:,1].mean())
 print(k,results[k])
fig,axs=plt.subplots(2,1,figsize=(11,5.7),sharex=True,layout='constrained')
for key,ax in zip(['portrait','red'],axs):
 for folder,name,label,color in [('context8',key,'上一版 8 秒','#8791a0'),('knee',key+'_step','旧版 20 帧','#ce7c15'),('unified8',key,'统一 8 秒','#00786b')]:
  a=np.loadtxt(base/folder/(name+'.csv'),delimiter=',',skiprows=1)
  t=a[:,0];s=a[:,2]
  ax.plot(t,s,label=label,color=color,linewidth=2.4 if folder=='unified8' else 1.5,drawstyle='steps-mid' if folder=='knee' else 'default')
  print(key,folder,'26.32/29.32',s[np.argmin(abs(t-26.32))],s[np.argmin(abs(t-29.32))],'hold',s[(t>=26.32)&(t<34.5)].mean())
 ax.set_xlim(25,36);ax.set_ylim(-.02,1.04);ax.set_xticks(np.arange(25,37))
 ax.set_ylabel('下蹲激活');ax.set_title('中心竖裁' if key=='portrait' else '横屏原片',loc='left');ax.grid(alpha=.2)
 ax.spines[['top','right']].set_visible(False)
axs[0].legend(loc='upper right',ncol=3,bbox_to_anchor=(1,1.25),frameon=False)
axs[1].set_xlabel('视频时间（秒）')
fig.savefig(dest/'red.png',dpi=145)
(dest/'metrics.json').write_text(json.dumps(results,indent=2))
