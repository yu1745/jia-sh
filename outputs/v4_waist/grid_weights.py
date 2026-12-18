from grid_report import *
def compare():
 r={}; preds=[]; bands=[];stats=[]
 for sub in ['space','space_original']:
  folder=out/sub
  arr=np.stack([np.load(folder/f'336_{s}.npy') for s in [11,23,37]])
  v=arr.mean(0);preds.append(v)
  b=[]
  for lo,hi in zip([0,.1,.2,.35,.5,.65],[.1,.2,.35,.5,.65,2]):
   z=(h>=lo)&(h<hi)
   b.append([float(h[z].mean()),float(v[z].mean()),int(len(np.unique(ids[:159][z.any(1)])))])
  bands.append(np.array(b))
  m=metrics(v,h)
  m['prec']=float(g[v>=.35].mean()) if (v>=.35).any() else 0
  m['r_strong']=float(corr(v[g],h[g]))
  m['seed_r']=[float(corr(z,h)) for z in arr]
  m['per_band']=b
  r[sub]=m
  print(sub,m,flush=True)
  stats.append(boot(v))
 ci=np.percentile(stats[1]-stats[0],[2.5,97.5],axis=0).T.tolist()
 r['delta_original_minus_tuned_r_gain_mae_strong_ci']=ci
 print(ci)
 (folder/'comparison.json').write_text(json.dumps(r,indent=2))
 fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained',gridspec_kw={'width_ratios':[1,1.35]})
 keys=['r','gain','ap','recall']
 axes[0].plot([0,.82],[0,.82],ls='--',c='#b0b4ba',label='理想值')
 for i,(tag,label,color) in enumerate([('space','项目微调','#496994'),('space_original','原始预训练','#007960')]):
  a=bands[i];axes[0].plot(a[:,0],a[:,1],'o-',color=color,label=label)
  bars=axes[1].barh(np.arange(4)+(i-.5)*.37,[r[tag][k] for k in keys],.35,label=label,color=color)
  axes[1].bar_label(bars,labels=[f"{r[tag][k]:.3f}" if k=='r' else f"{r[tag][k]:.1%}" for k in keys],padding=4)
 axes[0].set(xlabel='V4 标签强度',ylabel='预测均值',title='强度分组');axes[0].legend(frameon=False)
 axes[1].set(yticks=np.arange(4),yticklabels=['强度相关系数','强帧幅度保留率','强帧 AP','强帧召回率'],xlim=(0,max(.65,max(r[tag][k] for tag in ['space','space_original'] for k in keys)*1.25)),title='同一测试集 · 强帧阈值 0.35')
 axes[1].invert_yaxis()
 fig.suptitle('V-JEPA 第 12 层 · 全图 336 格 · 3 次训练取预测均值',fontsize=15)
 fig.savefig(folder/'comparison.png',dpi=145)
if __name__=='__main__':compare()
