from follow_eval import *
g=np.tile(np.load(B/'synthetic.npz')['truth'],(3,1,1))
d=delta(g)[...,2];mv=abs(d)>=.08;quiet=abs(d)<=.02
rows=[]
for n in names:
 for mode,p in dict(np.load(E/f'{n}_test.npz')).items():
  q=delta(p)[...,2]
  for fp in (.03,.05,.08):
   th=np.quantile(abs(q[quiet]),1-fp,method='higher')
   rows.append(dict(model=n,mode=mode,target=fp,threshold_cm=th*100,fp=pct(abs(q[quiet])>=th),recall=pct(sign(q[mv],th)==np.sign(d[mv]))))
write2('matched_fp.csv',rows)
for r in rows:
 if r['target']==.05:print(r)
