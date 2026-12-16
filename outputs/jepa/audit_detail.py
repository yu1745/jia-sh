from audit_metrics import *
def detail():
 a=dict(np.load(B/'synthetic.npz'));g=a['truth'];rows=[];ev=[];cl=[]
 for name in names:
  p=np.stack([a[name+str(j)] for j in range(3)])
  d=delta(g)[...,2];q=delta(p)[...,2]
  u=np.broadcast_to(d,q.shape);mv=abs(u)>=.08;quiet=abs(u)<=.02
  for s in [.02,.04,.05,.06,.08,.10,.12]:
   v=sign(q,s);sub=mv&(abs(q)<s)
   rows.append(dict(model=name,threshold=s,correct=pct(v[mv]==np.sign(u[mv])),miss=pct(sub[mv]),reverse=pct(v[mv]==-np.sign(u[mv])),quiet_false=pct(v[quiet]!=0),subcorrect=pct(q[sub]*u[sub]>0),sub_cm=np.median(abs(q[sub]))*100,ratio=np.median(q[mv]/u[mv])))
  for i,id in enumerate(a['ids']):
   for j in range(3):
    y=g[i,:,2];z=p[j,i,:,2]
    norm=lambda x:x/max(.01,abs(x).max())
    cl.append(dict(model=name,id=id,view=j,truth_range=np.ptp(y),pred_range=np.ptp(z),peak_mae=abs(norm(y)-norm(z)).mean(),mm=abs(y-z).mean()*1000,zero_mm=abs(y).mean()*1000,peak_zero=abs(norm(y)).mean(),end_mm=abs(y[-1]-z[-1])*1000))
 for i,id in enumerate(a['ids']):
  gt=events(g[i]);q=[]
  for j in range(3):
   matches=[dict(compare(gt,events(a[name+str(j)][i]))) for name in names]
   for event in gt:
    ev.append(dict(id=id,view=j,t=event[1]/30,deg=event[4],**{name:round(1000*(h[event][2]-event[2])/30) if event in h else '' for name,h in zip(names,matches)}))
 co=[e for e in ev if all(e[n]!='' for n in names)]
 print('common turns',len(co),'all events',len(ev),'unique actions',len(set(e['id'] for e in ev)))
 for n in names:
  print(n,'common abs',np.mean([abs(e[n]) for e in co]),'median',np.median([abs(e[n]) for e in co]))
  for k in [True,False]:
   sel=[c for c in cl if c['model']==n and (c['truth_range']<.30)==k]
   print(k,len(sel),[(s,round(float(np.mean([c[s] for c in sel])),4)) for s in ['mm','zero_mm','peak_mae','peak_zero','end_mm']])
 write('depth_thresholds.csv',rows);write('matched_turns.csv',ev);write('depth_clips.csv',cl)
if __name__=='__main__':detail()
