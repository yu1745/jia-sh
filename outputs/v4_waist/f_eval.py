from e_train import *
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.special import expit
from infer import combine
from network import actions,axes
def choose(score,t,p):
 idx=np.argsort(-score.ravel());act=abs(t.ravel())>=.35
 tp=np.cumsum((act&(t.ravel()*p.ravel()>0))[idx])
 f=2*tp/(np.arange(len(idx))+1+act.sum())
 ordered=score.ravel()[idx]
 f[:-1][ordered[:-1]==ordered[1:]]=0
 return float(ordered[f.argmax()])
def stats(h,t,p):
 a=abs(t)>=.35
 tp=(a&h&(t*p>0)).sum()
 return [float(v) for v in [tp/max(h.sum(),1),tp/a.sum(),2*tp/(h.sum()+a.sum()),(h&~a).sum()/(~a).sum()]]
y=targets()[0]
results={}
for tag in ['F']:
 raw=np.load(dest/f'{tag}_scores.npy')
 d,z=raw[:34],raw[34:193]
 a,b,c=np.load(dest/'D_synth_gradient.npy')
 results[tag]={}
 for j,(k,name) in enumerate(zip(cols,tags)):
  p=z[:,:,k];t=y[test,:,k];active=abs(t)>=.35;v=abs(p)
  scores={'amp':(abs(d[:,:,k]),v)}
  if tag=='F':scores['cls']=(expit(d[:,:,38+j]),expit(z[:,:,38+j]))
  r=dict(active=int(active.sum()),dev_active=int((abs(y[dev,:,k])>=.35).sum()),grad_share=b[j]/c[j],ntrain=a[j],target=abs(t[active]).mean(),pred=v[active].mean(),mae=abs(t-p)[active].mean(),direction=(t[active]*p[active]>0).mean(),fixed=stats(v>=.35,t,p))
  for method,(u,w) in scores.items():
   thr=choose(u,y[dev,:,k],d[:,:,k])
   r[method]=dict(threshold=thr,ap=average_precision_score(active.ravel(),w.ravel()),auc=roc_auc_score(active.ravel(),w.ravel()),cal=stats(w>=thr,t,p))
  mag=z[:,:,42+j]
  gate=expit(z[:,:,38+j])>=r['cls']['threshold']
  r['conditional_mae']=abs(mag[active]-abs(t[active])).mean()
  r['all_gate_mae']=abs(gate*mag*np.sign(p)-t).mean()
  r['all_raw_mae']=abs(p-t).mean()
  print('MAE',r['conditional_mae'],r['all_gate_mae'],r['all_raw_mae'])
  for key in ['grad_share','ntrain']:del r[key]
  results[tag][name]=r
  m=r.get('cls',r['amp'])
  print(tag,name,r['dev_active'],np.round([r['pred'],r['mae'],r['amp']['ap'],m['ap'],m['threshold'],*m['cal']],4))
 pred=combine(raw[193:],888,np.arange(0,649,72))
 yaw=axes(decode(actions(torch.tensor(pred[:,:34]).float()),torch.tensor(cmix)).numpy())[:,5]
 results[tag]['real']=[float(pred[60,13]),float(pred[527,6]),float(abs(np.diff(yaw)).mean()*30)]
 print(results[tag]['real'])
(dest/'F_metrics.json').write_text(json.dumps(results,default=float,indent=2))
