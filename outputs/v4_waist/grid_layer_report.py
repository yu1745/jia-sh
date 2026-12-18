from grid_report import *
import csv
root=out/'layers'
def report():
 entries={}; b={}; values={};hist={}
 for level in [3,6,8,9,12]:
  folder=(out/'space_original') if level==12 else (root/str(level))
  if not all((folder/f'336_{s}.json').exists() for s in [11,23,37]):continue
  arr=np.stack([np.load(folder/f'336_{s}.npy') for s in [11,23,37]])
  histories=[json.loads((folder/f'336_{s}.json').read_text()) for s in [11,23,37]]
  assert all(len(e['dev'])==12 for e in histories)
  hist[level]=np.array([e['dev'] for e in histories])[:,:,1]
  assert np.isfinite(arr).all() and (arr>=0).all() and (arr<=1).all()
  v=arr.mean(0)
  m=metrics(v,h)
  m['prec']=float(g[v>=.35].mean()) if (v>=.35).any() else 0
  m['r_strong']=float(corr(v[g],h[g]))
  m['dev_mean_best']=float(hist[level].max(1).mean())
  m['pred_gt_over_065']=float(v[h>=.65].mean())
  m['strong_mean']=float(v[g].mean())
  m['seed_r']=[float(corr(z,h)) for z in arr]
  m['beststeps']=[e['at'] for e in histories]
  m['bands']=[]
  for lo,hi in zip([0,.1,.2,.35,.5,.65],[.1,.2,.35,.5,.65,2]):
   z=(h>=lo)&(h<hi)
   m['bands'].append([float(h[z].mean()),float(v[z].mean()),int(len(np.unique(ids[:159][z.any(1)])))])
  entries[level]=m;b[level]=boot(v);values[level]=v
 for lv,m in entries.items():
  m['delta_vs_12_r_gain_strong_mae_95']=np.percentile(b[lv]-b[12],[2.5,97.5],axis=0).T.tolist()
  print(lv,*[round(m[k],4) for k in ['dev_mean_best','r','ap','gain','strong','mae','recall','prec','r_strong','pred_gt_over_065']],np.round(m['seed_r'],4),m['beststeps'],np.round(m['delta_vs_12_r_gain_strong_mae_95'],4).tolist())
 (root/'comparison.json').write_text(json.dumps(entries,indent=2))
 with (root/'comparison.csv').open('w',newline='') as f:
  keys=[k for k,a in entries[12].items() if not isinstance(a,list)]
  w=csv.writer(f);w.writerow(['layer']+keys)
  for lv,m in entries.items():w.writerow([lv]+[m[k] for k in keys])
 colors={3:'#a95c32',6:'#775493',8:'#426093',9:'#037d70',12:'#334259'}
 fig,axs=plt.subplots(1,3,figsize=(14,4.4),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.3]})
 for ax,col,title in zip(axs[:2],['r','gain'],['逐帧强度相关系数','强帧幅度保留率']):
  vs=[m[col] for m in entries.values()]
  bars=ax.barh([f'第 {lv} 层' for lv in entries],vs,color=[colors[lv] for lv in entries])
  ax.bar_label(bars,labels=[(f'{z:.3f}' if col=='r' else f'{z:.1%}') for z in vs],padding=4)
  ax.set(xlim=(0,max(vs)*1.3),title=title);ax.invert_yaxis()
  for i,m in enumerate(entries.values()):
   if col=='r':ax.scatter(m['seed_r'],[i]*3,s=20,c='#f6aa37',edgecolor='white',linewidth=.6,zorder=3)
 ax=axs[2]
 ax.plot([0,.8],[0,.8],ls='--',c='#b0b4ba',label='理想值')
 for lv,m in entries.items():
  a=np.array(m['bands'])
  ax.plot(a[:,0],a[:,1],'.-',lw=2,c=colors[lv],label=f'第 {lv} 层')
 ax.set(title='分组强度对照',xlabel='V4 评分器强度',ylabel='预测均值',ylim=(0,.85));ax.legend(frameon=False,loc='upper left',fontsize=9)
 fig.suptitle('原版 V-JEPA  ·  全图 336 格  ·  三次预测取平均  ·  橙点为单次结果',fontsize=15)
 fig.savefig(root/'comparison.png',dpi=145);plt.close(fig)
if __name__=='__main__':report()
