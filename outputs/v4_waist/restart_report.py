"""Matched metric report. Never select checkpoints or thresholds using test predictions."""
from restart_train import *
from grid_report import boot,plt,w
from sklearn.metrics import average_precision_score
import csv
labels=np.load(D/'labels.npz')
def folder(tag):
 return (gp.out/'space_original') if tag=='A_old' else D/tag
def loaded(tag):
 f=folder(tag)
 simple=tag.split('_')[-1] in ('old','strength')
 if not all((f/((f'336_{s}' if simple else str(s))+'.json')).exists() for s in seeds):return None
 if simple:return np.stack([np.load(f/f'336_{s}.npy') for s in seeds])
 return np.stack([np.load(f/f'{s}.npz')['test'] for s in seeds])
def stats(v,h):
 a=h>=.35;b=v>=.35
 z=gp.metrics(v,h)
 z['prec']=float(a[b].mean()) if b.any() else 0
 z['fp']=float(b[~a].mean())
 z['f1']=float(2*(a&b).sum()/(a.sum()+b.sum()))
 z['peak']=float(v[h>=.65].mean());z['truth_peak']=float(h[h>=.65].mean())
 z['strong_mean']=float(v[a].mean())
 z['truth_strong']=float(h[a].mean())
 z['within']=float(gp.corr(v-v.mean(1,keepdims=True),h-h.mean(1,keepdims=True)))
 return z
def paired(v,h):
 def avg(a):return w@a.mean(1)/len(a)
 g=h>=.35;pr=v>=.35
 a=avg(v);b=avg(h)
 return np.column_stack([(avg(v*h)-a*b)/np.sqrt((avg(v*v)-a*a)*(avg(h*h)-b*b)),avg(v*g)/avg(h*g),avg(abs(v-h)*g)/avg(g),2*avg(g&pr)/(avg(g)+avg(pr))])
def run():
 report={};bts={};devs={};preds={}
 for tag in ['A_old','B_old','A_strength','B_strength']+['B_'+k for k in names]:
  x=loaded(tag)
  if x is None:continue
  h=labels['old' if tag.endswith('_old') else 'strength'][:159]
  phase=None
  if tag=='B_dual':
   phase=x.mean(0)[...,1]
   x=x[...,0]
  v=x.mean(0);report[tag]=z=stats(v,h)
  preds[tag]=v
  z['seed_r']=[float(gp.corr(vv,h)) for vv in x]
  if phase is not None:
   a=labels['phase'][:159];g=abs(a)>=.35
   z.update(signed_r=float(gp.corr(phase,a)),sign_acc=float((phase[g]*a[g]>0).mean()),phase_mae=float(abs(a-phase).mean()))
  if tag[2:] in names:
   dv=np.stack([np.load(folder(tag)/f'{s}.npz')['dev'] for s in seeds]).mean(0)
   if dv.ndim==3:dv=dv[...,0]
   devs[tag]=criterion(stats(dv,labels['strength'][159:193]))
   z['dev_criterion']=devs[tag]
  bts[tag]=paired(v,h)
  print(tag,*[round(z[k],4) for k in ['r','ap','gain','strong','mae','recall','prec','fp','f1','within']],round(devs.get(tag,0),4),z.get('signed_r',''),z.get('sign_acc',''),flush=True)
 edges=[('A_old','B_old'),('A_strength','B_strength'),('B_strength','B_plain'),('B_plain','B_weighted'),('B_weighted','B_open'),('B_open','B_track'),('B_track','B_dual'),('A_strength','B_dual')]
 if devs:
  best=max(devs,key=devs.get);print('dev choice',best);edges.extend([('A_strength',best),('B_plain',best)])
 delta={a+' to '+b:np.percentile(bts[b]-bts[a],[2.5,97.5],axis=0).T.tolist() for a,b in edges if a in bts and b in bts}
 (D/'summary.json').write_text(json.dumps(dict(metrics=report,dev_selection=devs,delta_ci_r_gain_strongMAE_f1=delta),indent=2))
 with (D/'compare.csv').open('w',newline='') as f:
  cols=['r','ap','gain','strong','mae','prec','recall','fp','f1','within','signed_r','sign_acc','dev_criterion']
  wr=csv.writer(f);wr.writerow(['tag']+cols)
  for tag,row in report.items():wr.writerow([tag]+[row.get(k,'') for k in cols])
 if len(devs)!=len(names):return
 tags=['A_strength','B_strength']+list(devs)
 labels_cn=['交错 20','连续 20','统一选点对照','加权回归','取消中心偏置','逐格时序','逐格时序 + 方向']
 fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained',sharey=True)
 for ax,key,title in zip(axs,['r','ap','strong'],['逐帧强度相关 ↑','强帧 AP ↑','强帧绝对误差 ↓']):
  vals=[report[t][key] for t in tags]
  bars=ax.barh(labels_cn,vals,color=['#00685f' if t==best else '#778aa3' if i<2 else '#3479a1' for i,t in enumerate(tags)])
  ax.set(xlim=(0,max(vals)*1.24),title=title)
  ax.bar_label(bars,labels=[f'{v:.3f}' for v in vals],padding=4)
 axs[0].invert_yaxis()
 fig.suptitle('持续扭胯幅度 · 53 个未参与训练的动作 × 3 个人体 · 绿色为开发集选出的新方案',fontsize=14)
 fig.savefig(D/'compare.png',dpi=145);plt.close(fig)
 h=labels['strength'][:159];sel=np.argsort(-(h[:53]>.35).sum(1))[:6]
 fig,axs=plt.subplots(3,2,figsize=(13,7),layout='constrained',sharex=True,sharey=True)
 for i,ax in zip(sel,axs.ravel()):
  for arr,name,col in [(h,'幅度标签','#172939'),(preds['A_strength'],'交错基线','#b5793b'),(preds[best],'开发集选中方案','#007c69')]:
   ax.plot(np.arange(240)/30,arr[i],c=col,label=name,lw=1.6)
  ax.set(title=f'VMD {ids[i]}',ylim=(0,1.05),xlim=(0,8))
  ax.axhline(.35,lw=.8,ls='--',c='#9fadbb')
 axs[0,0].legend(fontsize=8,frameon=False,ncol=3,loc='upper right')
 fig.suptitle('按强帧数取前六个测试动作 · 每个动作只展示第一种外观 · 横轴为秒',fontsize=14)
 fig.savefig(D/'traces.png',dpi=145);plt.close(fig)
if __name__=='__main__':run()
