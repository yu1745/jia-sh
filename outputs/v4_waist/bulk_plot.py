from pathlib import Path
import numpy as np,json
import matplotlib.pyplot as plt
p=Path(__file__).parent/'hip1024'
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
d={i.stem:json.loads(i.read_text()) for i in p.glob('*_*.json') if i.stem[0].isdigit()}
for tag,r in d.items():
 print(tag,*[round(r[a][b]*100,2) for a in ('full','strong') for b in ('precision','recall','f1','ap','fp')])
fig,axs=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
for j,(key,label) in enumerate([('full','全部 159 个测试窗口'),('strong','强扭胯子集 · 24 个窗口')]):
 for k,(metric,name) in enumerate([('f1','方向正确的 F1'),('ap','存在性 AP')]):
  ax=axs[j,k]
  for count,color,title in [(8,'#156c88','混合'),(16,'#df682d','纯合成')]:
   v=[d.get(f'{n}_{count}',{}).get(key,{}).get(metric,np.nan)*100 for n in (16,64,256,1024)]
   ax.plot(range(4),v,marker='o',label=title,c=color,lw=2)
  ax.axhline(d['0_0'][key][metric]*100,ls='--',c='#778391',label='仅原始 VMD')
  ax.set_xticks(range(4),[16,64,256,1024])
  ax.set(title=label+' · '+name,ylabel='百分比',xlabel='合成窗口数')
  ax.grid(alpha=.21)
axs[0,0].legend(ncol=3,fontsize=8)
fig.savefig(p/'scale.png',dpi=140)
