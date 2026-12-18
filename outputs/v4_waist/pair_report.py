from pathlib import Path
import numpy as np,json
from sklearn.metrics import average_precision_score,roc_curve
D=Path(__file__).parent/'restart';P=D/'paired'
y=np.load(P/'data.npz')['y'][...,0]
h=y[:159];g=h>=.35
import sys
new=['pre','pre_var','late','late_var']
features='--features' in sys.argv
variants=['center','split','calibrate']
offsets='--offsets' in sys.argv
factorial='--factorial' in sys.argv
arms=['control','contrast','means','both']
out=P/'factorial' if factorial else P/'offsets' if offsets else P/'features' if features else P
last='both' if factorial else 'calibrate' if offsets else 'late_var' if features else 'strong'
seeds=[i for i in [11,23,37] if (out/f'{last}_{i}.json').exists()]
def residuals(t):
 e=t.astype(float)-t.mean(0,dtype=float)
 b=e.mean(2,keepdims=True)
 return dict(offset=(b*b).mean((0,2)),dynamic=((e-b)**2).mean((0,2)),
             level_error=((t.mean(2)-h[:53].mean(1))**2).mean(0))
def stats(v,h):
 a=h>=.35;b=v>=.35
 fp,tp,_=roc_curve(a.ravel(),v.ravel())
 return dict(r=np.corrcoef(v.ravel(),h.ravel())[0,1],ap=average_precision_score(a.ravel(),v.ravel()),mae=abs(v-h).mean(),strong=abs(v[a]-h[a]).mean(),gain=v[a].mean()/h[a].mean(),recall=b[a].mean(),precision=a[b].mean() if b.any() else 0,fpr=b[~a].mean(),f1=2*(a&b).sum()/(a.sum()+b.sum()),recall02=tp[fp<=.02].max())
def contrasts(v):
 def diff(x):
  t=x.reshape(-1,30,8).mean(2)
  return t[:,:,None]-t[:,None,:]
 real=diff(h);pred=diff(v);keep=real>=.20
 count=keep.sum((1,2))
 return ((pred*keep).sum((1,2))/(real*keep).sum((1,2)).clip(1e-8),count>0)
def metrics(v):
 s=stats(v,h)
 if factorial:
  gains,ok=contrasts(v)
  s.update(contrast_gain=gains[ok].mean(),eligible=int(ok.sum()))
 t=v.reshape(3,53,240)
 s.update({k:np.sqrt(a.mean()) for k,a in residuals(t).items()})
 s['relative_offset']=s['offset']/v.std()
 # Center and scale across all frames, so shrinking scores alone cannot help.
 spread=np.ptp(t,axis=0)
 s.update(relative_span=spread.mean()/v.std(),sd=v.std(),strong_span=spread[g[:53]].mean(),
          look_corr=np.corrcoef(t.reshape(3,-1))[np.triu_indices(3,1)].mean())
 s.update(span=np.ptp(t,axis=0).mean(),flips=np.ptp((t>=.35).astype(int),axis=0).mean(),looks=[stats(i,h[:53]) for i in t])
 return s
rng=np.random.default_rng(26)
w=rng.multinomial(53,np.ones(53)/53,size=5000)
def boot(v):
 def f(a):return w@a.reshape(3,53,-1).mean((0,2))/53
 b=v>=.35
 span=w@np.ptp(v.reshape(3,53,240),axis=0).mean(1)/53
 extra={k:np.sqrt(w@a/53) for k,a in residuals(v.reshape(3,53,240)).items()}
 extra['relative_offset']=extra['offset']/np.sqrt(f(v*v)-f(v)**2)
 if factorial:
  gains,ok=contrasts(v)
  extra['contrast_gain']=(w@gains.reshape(3,53).sum(0))/(w@ok.reshape(3,53).sum(0))
 return dict(**extra,span=span,relative_span=span/np.sqrt(f(v*v)-f(v)**2),gain=f(v*g)/f(h*g),fpr=f(b&~g)/f(~g),recall=f(b&g)/f(g),strong=f(abs(v-h)*g)/f(g),f1=2*f(b&g)/(f(b)+f(g)))
def load(k,i):return np.load(D/f'B_open/{i}.npz' if k=='previous' else (P/'factorial' if k in arms else P/'offsets' if k in variants else P/'features' if k in new else P)/f'{k}_{i}.npz')
if __name__=='__main__':
 assert seeds
 report={};scores={};booted={}
 print('seeds',seeds)
 for k in (arms if factorial else ['previous','unified','augment','match','strong']+(new if features or offsets else [])+(variants if offsets else [])):
  data=[load(k,i) for i in seeds]
  a=np.mean([x['dev'] for x in data],0);u=stats(a,y[159:193])
  score=u['r']+.5*u['ap']-u['mae']-u['strong']
  if k!='previous':
   gap=abs(a-np.mean([x['alt'] for x in data],0)).mean()
   u.update(gap=gap)
   scores[k]=score-gap
  t=np.mean([x['test'] for x in data],0);v=metrics(t)
  report[k]=dict(dev=u,test=v,seeds=[metrics(x['test']) for x in data])
  booted[k]=boot(t)
  if factorial:print(k,'RMS, contrast',v['offset'],v['contrast_gain'])
  if offsets:print(k,'RMS',*[round(v[m],6) for m in ['offset','dynamic','level_error','relative_offset']])
  print(k,round(float(scores.get(k,0)),4),*[round(float(v[m]),4) for m in ['span','flips','ap','strong','gain','precision','recall','fpr','f1','recall02']], [round(float(c['fpr']),4) for c in v['looks']])
 cis={}
 edges=[('previous','unified'),('unified','augment'),('augment','match'),('augment','strong')]
 if offsets:edges=[(k,t) for k in ['late','augment'] for t in variants]+[('center','split')]
 if factorial:edges=[('control',k) for k in arms[1:]]+[('contrast','both'),('means','both')]
 if features:edges+=[(k,t) for k in ['augment','unified'] for t in new]+[('pre','pre_var'),('late','late_var')]
 for left,right in edges:
  cis[left+'-'+right]={k:np.percentile(booted[right][k]-x,[2.5,97.5]).tolist() for k,x in booted[left].items()}
 choice=max(scores,key=scores.get)
 print('dev choice',choice)
 if len(seeds)==3:(out/'report.json').write_text(json.dumps(dict(metrics=report,ci=cis,scores=scores,choice=choice),default=float,indent=2))
