from pathlib import Path
import numpy as np,json
import matplotlib.pyplot as plt
p=Path(__file__).parent/'dual/overfit_each'
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
fig,axs=plt.subplots(2,2,figsize=(11,6),layout='constrained')
for j,(tag,name) in enumerate([('multi','多动作与朝向'),('hip','只训练扭胯')]):
 z=json.loads((p/f'{tag}.json').read_text())
 a=np.load(p/f'{tag}.npz');h=a['truth'];q=a['pred']
 hit=(abs(h)>=.35)&(abs(q)>=.35)&(q*h>0)
 prec=hit.sum(1)/(abs(q)>=.35).sum(1).clip(1);rec=hit.sum(1)/(abs(h)>=.35).sum(1)
 print(tag,'pass',sum(np.minimum(prec,rec)>=.95),'min',prec.min(),rec.min(),'first',next((r['step'] for r in z['log'] if min(r['precision'],r['recall'])>=.95),None),'mean abs',abs(h[abs(h)>=.35]).mean())
 print(z['best'],z['held'])
 ax=axs[0,j]
 for key,label,c in [('precision','精确率','#195f97'),('recall','召回率','#d85a26')]:
  ax.plot([r['step'] for r in z['log']],[100*r[key] for r in z['log']],label=label,c=c)
 ax.axhline(95,c='#63936d',ls='--');ax.set(title=name,xlabel='训练步数',ylabel='百分比',ylim=(0,103));ax.legend(loc='lower right')
 ax=axs[1,j];t=np.arange(240)/30
 ax.plot(t,h[0],label='评分器标签',c='#195f97',lw=2.5)
 ax.plot(t,q[0],label='模型预测',c='#d85a26',ls='--')
 for v in [-.35,.35]:ax.axhline(v,c='#63936d',ls=':',alpha=.7)
 ax.legend(ncol=2,loc='upper right');ax.set(title='同一训练窗口 · 598 号',xlabel='时间（秒）',ylabel='扭胯激活',ylim=(-1.1,1.3))
for ax in axs.flat:ax.grid(alpha=.15)
fig.savefig(p/'curve.png',dpi=150)
