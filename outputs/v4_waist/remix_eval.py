from remix_train import *
import matplotlib.pyplot as plt
import csv
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
def stats(a,p,threshold=.35):
 pos=abs(a)>=.35;det=abs(p)>=threshold;hit=pos&det&(a*p>0)
 return [float(hit.sum()/max(1,det.sum())),float(hit.sum()/pos.sum()),float(2*hit.sum()/(pos.sum()+det.sum())),float((det&~pos).sum()/(~pos).sum())]
def choose(h,p):
 ix=np.argsort(-abs(p.ravel()))
 a=abs(h)>=.35
 tp=np.cumsum((a&(p*h>0)).ravel()[ix])
 score=2*tp/(np.arange(len(ix))+1+a.sum())
 order=abs(p.ravel()[ix]);score[:-1][order[:-1]==order[1:]]=0
 return float(order[score.argmax()])
def main():
 a=t[test]
 xd=read(data['idx'][dev])
 un,inv=np.unique(data['ids'][test],return_inverse=True)
 weight=np.random.default_rng(42).multinomial(len(un),np.ones(len(un))/len(un),size=2000)[:,inv]
 def boot(p):
  gold=abs(a)>=.35;det=abs(p)>=.35;hit=gold&det&(a*p>0)
  return 2*(weight@hit.sum(1))/(weight@(gold.sum(1)+det.sum(1))).clip(1)
 older=HERE/'hip1024'
 baseline=boot(np.load(older/'1024_8.npy'))
 rows=[]
 for group,folder,tag in [('old',older,'0_0'),('old',older,'1024_8'),('old',older,'1024_16')]+[('new',path,f'{n}_{k}_{s}') for s in [300,1024] for n in [256,1024,4096] for k in [8,16]]:
  if not (folder/f'{tag}.json').exists():continue
  p=np.load(folder/f'{tag}.npy')
  m=ActionOnly()
  m.load_state_dict(torch.load(folder/f'{tag}.pt',map_location='cpu',weights_only=True))
  u=choose(t[dev],infer(m.cuda().eval(),xd))
  low,high=np.percentile(boot(p)-baseline,[2.5,97.5])
  r=[group,tag,*stats(a,p),metrics(p,a)['ap'],stats(a[mask],p[mask])[2],u,*stats(a,p,u),low,high]
  rows.append(r);print(group,tag,np.round(r[2:],4))
 with (path/'compare.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow('group tag precision recall f1 fp ap strong_f1 dev_threshold cal_precision cal_recall cal_f1 cal_fp low high'.split());w.writerows(rows)
 fig,axs=plt.subplots(1,3,figsize=(13,5.5),layout='constrained',sharey=True)
 names=[('原始 16' if tag=='0_0' else ('固定脚步' if g=='old' else '重组')+' '+tag.split('_')[0]+(' 混合' if tag.split('_')[1]=='8' else ' 纯')+' · '+tag.split('_')[-1] if g=='new' else '固定脚步 '+tag.split('_')[0]+(' 混合' if tag.endswith('_8') else ' 纯')) for g,tag,*v in rows]
 for ax,col,title in zip(axs,[4,6,7],['完整集 F1','完整集 AP','强扭胯子集 F1']):
  vals=[r[col]*100 for r in rows]
  bars=ax.barh(range(len(rows)),vals,color=['#8895a4' if r[0]=='old' else '#237c83' if '_8_' in r[1] else '#d28a3d' for r in rows])
  ax.bar_label(bars,fmt='%.1f',padding=3)
  ax.set(yticks=range(len(rows)),yticklabels=names,xlim=(0,max(vals)*1.22),title=title+' (%)')
 axs[0].invert_yaxis();fig.savefig(path/'result.png',dpi=145)
if __name__=='__main__':main()
