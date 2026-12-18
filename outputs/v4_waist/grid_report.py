from grid_probe import *
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
names={4:'局部 4',16:'局部 16',64:'局部 64',84:'全图 84',336:'全图 336'}
h=y[:159];g=h>=.35
_,inv=np.unique(ids[:159],return_inverse=True)
assert len(np.unique(inv))==53
w=np.random.default_rng(42).multinomial(53,np.full(53,1/53),size=5000)[:,inv].astype(float)
def boot(v):
 def avg(a):return w@a.mean(1)/159
 a=avg(v);b=avg(h)
 return np.column_stack([(avg(v*h)-a*b)/np.sqrt((avg(v*v)-a*a)*(avg(h*h)-b*b)),avg(v*g)/avg(h*g),avg(abs(v-h)*g)/avg(g)])
def audit():
 curves={};boots={};results={};diffs={}
 for k in names:
  arr=[np.load(dest/f'{k}_{s}.npy') for s in [11,23,37] if (dest/f'{k}_{s}.json').exists()]
  if len(arr)!=3:continue
  v=np.mean(arr,0)
  m=metrics(v,h)
  m['prec']=float(g[v>=.35].mean()) if (v>=.35).any() else 0
  m['r_strong']=float(corr(v[g],h[g]))
  m['seed_r']=[float(corr(z,h)) for z in arr]
  m['per_band']=[]
  for lo,hi in zip([0,.1,.2,.35,.5,.65],[.1,.2,.35,.5,.65,2]):
   z=(h>=lo)&(h<hi)
   m['per_band'].append([float(h[z].mean()),float(v[z].mean()),int(len(np.unique(ids[:159][z.any(1)])))])
  results[k]=m;boots[k]=boot(v);curves[k]=v
  print(k, np.round([m[b] for b in ['r','ap','gain','strong','mae','recall','prec','r_strong']]+m['seed_r'],4))
 for a,b in [(4,16),(16,64),(16,84),(64,336),(84,336),(4,336)]:
  if a in boots and b in boots:
   ci=np.percentile(boots[b]-boots[a],[2.5,97.5],axis=0).T
   diffs[f'{a}-{b}']=ci.tolist()
   print(a,b,np.round(ci,4).tolist())
 if not results:return
 (dest/'report.json').write_text(json.dumps(dict(metrics=results,delta_ci_r_gain_strongMAE=diffs),indent=2))
 colors=['#8193a6','#567594','#344d68','#2c9b8b','#006353']
 fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.35]})
 for ax,col,title in zip(axs[:2],['r','gain'],['逐帧强度相关系数','强扭胯幅度保留率']):
  values=[m[col] for m in results.values()]
  bars=ax.barh([names[k] for k in results],values,color=colors)
  ax.bar_label(bars,labels=[(f'{z:.3f}' if col=='r' else f'{z:.1%}') for z in values],padding=4)
  ax.set(xlim=(0,max(values)*1.3),title=title);ax.invert_yaxis()
  for i,m in enumerate(results.values()):
   if col=='r':ax.scatter(m['seed_r'],[i]*3,s=20,c='#f6aa37',edgecolor='white',linewidth=.6,zorder=3)
 ax=axs[2]
 ax.plot([0,.8],[0,.8],ls='--',c='#b0b4ba',label='理想值')
 for (k,m),c in zip(results.items(),colors):
  a=np.array(m['per_band'])
  ax.plot(a[:,0],a[:,1],'.-',lw=2,c=c,label=names[k])
 ax.set(title='按标签强度分组',xlabel='V4 评分器强度',ylabel='预测均值',ylim=(0,.85));ax.legend(frameon=False,loc='upper left',fontsize=9)
 fig.suptitle('冻结 V-JEPA  ·  53 个测试动作 × 3 个人体  ·  3 次训练取预测均值',fontsize=15)
 fig.savefig(dest/'spatial.png',dpi=150)
 plt.close(fig)
if __name__=='__main__':audit()
