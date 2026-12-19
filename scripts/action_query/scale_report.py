"""Make a local, self-contained metric dashboard. The review movies are relative links."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import MultipleLocator
root=Path(__file__).resolve().parents[2]
out=root/'artifacts/action_query/roll_scale'
fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False})
palette={'A':'#526273','B':'#7854b9','C':'#1777c1','D':'#078563'}
seeds=[11,23,37]
names={'A':'原版 · 224 窗','B':'延长 · 224 窗','C':'5 倍 · 1,120 窗','D_best3000':'10 倍 · 2,240 窗','D':'10 倍 · 2,240 窗'}
budgets=dict(A=600,B=3000,C=3000,D_best3000=3000,D=6000)
def get_runs(tag):
 rows=[]
 for s in seeds:
  if tag=='A':
   vals=json.loads((out.parent/'roll8'/f'grid{s}.json').read_text())
   rows.append([dict(step=k,val=v) for k,v in vals])
  else:
   data=[json.loads(line) for line in (out/tag[0]/f'{s}.jsonl').read_text().splitlines() if line.strip()]
   rows.append([r for r in data if r['step']<=budgets[tag]])
 return rows
def aggregate(tag,field):
 tables=[{r['step']:r[field] for r in run if field in r} for run in get_runs(tag)]
 steps=sorted(set.intersection(*(set(t) for t in tables)))
 return steps,np.array([[t[i] for i in steps] for t in tables]).mean(0)

def curves(tags):
 fig,axes=plt.subplots(1,2,figsize=(11.6,4.2),layout='constrained')
 for col,(ax,key,label) in enumerate(zip(axes,['val','train_probe'],['独立验证集 · 32 个窗口','固定训练样本 · 原来的 32 个窗口'])):
  for tag in tags:
   if tag=='A' and col==1:continue
   steps,y=aggregate(tag,key)
   ax.plot(steps,y,color=palette[tag],lw=1.8,label=names[tag].split(' · ')[0],ls='--' if tag=='A' else '-')
  ax.set_title(label,loc='left',pad=10,fontsize=12)
  ax.set_xlabel('优化步数');ax.set_ylabel('侧倾 MAE (°)')
  ax.grid(axis='y',color='#dfe6ea');ax.tick_params(length=0,pad=6)
  ax.set_xlim(left=0)
  ax.legend(frameon=False,fontsize=9,ncol=2)
 fig.savefig(out/'curves.png',dpi=165)
 plt.close(fig)
def publish():
 scores=json.loads((out/'metrics.json').read_text())
 m=scores['metrics']
 tags=list(names)
 curves('ABCD')
 z=np.load(out/'predictions.npz')
 series={}
 for dataset in ['legacy','unseen','seen']:
  series[dataset]={t:z[dataset+'_'+t].round(2).astype('f8').round(2).tolist() for t in ['y','A','B','C','D']}
 chosen={t:[min((r for r in run if r['step']%75==0),key=lambda r:r['val'])['step'] for run in get_runs(t)] for t in tags}
 recipe=dict(metrics=m,ci=scores['reductions'],names=names,budgets=budgets,chosen=chosen,series=series)
 p=out.parent/'primitives'/'results.json'
 if p.is_file():
  recipe['transfer']=json.loads(p.read_text())
  a=np.load(p.with_suffix('.npz'))
  series['stream']={t:a['stream_'+t].astype(float).round(2).tolist() for t in ['y',*'ABCDEF']}
 html=Path(__file__).with_name('scale_report.html').read_text('utf8').replace('/*DATA*/',json.dumps(recipe,ensure_ascii=False,allow_nan=False,separators=(',',':')))
 (out/'report.html').write_text(html,encoding='utf8')
if __name__=='__main__':
 if '--curves' in sys.argv:curves(sys.argv[-1])
 else:publish()
