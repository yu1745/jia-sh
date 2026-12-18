from d_train import *
import csv
where=HERE/'competition';where.mkdir(exist_ok=True)
keys=list(data['names'])+extra
ids=data['ids'][test]
cols=[*range(32),34,35,36,37]
def avg(x,mask):return np.sum(x*mask,axis=1)/np.maximum(mask.sum(1),1)
def corr(x,y):
 return float(np.corrcoef(x.ravel(),y.ravel())[0,1]) if min(x.std(),y.std())>1e-9 else 0
def report(tag,z,y):
 p=z[:,:,cols];g=y[:,:,cols];h=g[:,:,13];v=p[:,:,13]
 act=abs(h)>=.35
 fn=act&((abs(v)<.35)|(v*h<=0));neg=abs(h)<.1
 rng=np.random.default_rng(42)
 rows=[]
 anywrong=((abs(p)>=.35)&(abs(g)<.1)).any(2)
 print(tag,'hit/miss',act.sum()-fn.sum(),fn.sum(),'other false',anywrong[fn].mean(),anywrong[neg].mean())
 for j,k in enumerate(keys):
  if j==13:continue
  t=g[:,:,j];a=p[:,:,j];inactive=abs(t)<.1
  m=fn&inactive;ctrl=neg&inactive
  both=(m.sum(1)>=3)&(ctrl.sum(1)>=3)
  if not both.any():continue
  dif=(avg(abs(a)>=.35,m)-avg(abs(a)>=.35,ctrl))[both]
  unique=np.unique(ids[both])
  dd=np.array([dif[ids[both]==i].mean() for i in unique])
  boot=rng.choice(dd,(2000,len(dd))).mean(1)
  e=abs(a)-abs(t);loss=abs(h)-abs(v)
  f=loss-avg(loss,m)[:,None];b=e-avg(e,m)[:,None]
  rows.append(dict(name=str(k),true_joint=float((abs(t[fn])>=.35).mean()),trigger=float((abs(a[fn])>=.35).mean()),wrong=float(((abs(a)>=.35)&m).sum()/fn.sum()),net=float(dd.mean()),lo=float(np.percentile(boot,2.5)),hi=float(np.percentile(boot,97.5)),n=len(dd),raw_corr=corr(abs(a),abs(v)),true_corr=corr(abs(t),abs(h)),miss_corr=corr(f[m],b[m]),sign_corr=corr(h[inactive],a[inactive])))
 for field in ['wrong','net','raw_corr','sign_corr']:
  print(field,[(r['name'],round(r[field],3)) for r in sorted(rows,key=lambda a:-abs(a[field]))[:6]])
 with (where/f'{tag}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
 y=targets()[0][test]
 for tag in ['base','D','D_synth']:
  z=torch.load(dest/f'{tag}_pred.pt',weights_only=True).numpy()[:159]
  report(tag,z,y)
