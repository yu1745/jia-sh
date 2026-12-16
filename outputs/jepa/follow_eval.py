from audit_real import *
E=B.parent/'followup'
def item(g,p):
 p=p[:,:12]
 err=rot(g,p)
 d=delta(g)[:,2];q=delta(p)[:,2];st=abs(d)<=.02;mv=abs(d)>=.08
 t=events(g);h=events(p);hits=compare(t,h)
 return dict(rot=err.mean(),severe=(err>90).mean()*100,first=err[:30].mean(),lat=abs(g[:,0]-p[:,0]).mean()*1000,up=abs(g[:,1]-p[:,1]).mean()*1000,mm=abs(g[:,2]-p[:,2]).mean()*1000,step_mm=abs(d-q).mean()*1000,
  quiet=st.sum(),false=(st&(abs(q)>=.08)).sum(),moves=mv.sum(),good=(mv&(sign(q)==np.sign(d))).sum(),rev=(mv&(sign(q)==-np.sign(d))).sum(),ng=len(t),npred=len(h),hits=len(hits),delay=sum(abs(a[2]-b[2])*1000/30 for a,b in hits),circles=sum(x[-1] for x in t),circlehit=sum(min(x[-1],y[-1]) for x,y in hits))
def aggregate(rows):
 v={k:np.array([r[k] for r in rows]) for k in rows[0] if k not in ('id','model','mode','stride','offset','view')}
 out={k:a.mean() for k,a in v.items()}
 for key,field,base in [('recall','hits','ng'),('precision','hits','npred'),('time_ms','delay','hits'),('dir','good','moves'),('reverse','rev','moves'),('fp','false','quiet'),('round','circlehit','circles')]:
  out[key]=out[field]/max(out[base],1e-10)*(1 if key=='time_ms' else 100)
 for k in ['ng','hits','npred','circles','circlehit']:out[k]=v[k].sum()
 return out
def confidence(new,old):
 # Group views and phases by motion before resampling.
 ids=sorted(set(r['id'] for r in new))
 assert [(r['id'],r.get('offset')) for r in new]==[(r['id'],r.get('offset')) for r in old]
 idx=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
 w=np.array([np.bincount(x,minlength=len(ids)) for x in idx],float)
 vals=[]
 for data in (new,old):
  a={k:w@np.array([sum(r[k] for r in data if r['id']==i) for i in ids]) for k in ('rot','severe','first','mm','step_mm','quiet','false','moves','good','ng','hits','npred')}
  vals.append({**{k:a[k]/len(data) for k in ('rot','mm','first','severe','step_mm')},**{k:100*a[x]/np.maximum(a[y],1) for k,x,y in [('dir','good','moves'),('fp','false','quiet'),('recall','hits','ng'),('precision','hits','npred')]}})
 return {k:np.quantile(vals[0][k]-vals[1][k],[.025,.975]).tolist() for k in vals[0]}
def short():
 a=dict(np.load(B/'synthetic.npz'));rows=[];summary=[];ci={}
 for n in names:
  path=E/f'{n}_test.npz'
  if not path.exists():continue
  test=dict(np.load(path))
  for mode,p in test.items():
   r=[dict(id=id,model=n,mode=mode,view=j,**item(a['truth'][i],p[65*j+i])) for j in range(3) for i,id in enumerate(a['ids'])]
   if mode=='base':ref=r
   if mode not in ['old','base']:ci[n+mode]=confidence(r,ref)
   summary.append(dict(model=n,mode=mode,**aggregate(r)));rows+=r
   print(n,mode,' '.join(f'{summary[-1][k]:.2f}' for k in ['rot','severe','first','mm','step_mm','dir','fp','recall','precision','time_ms']),flush=True)
 if rows:
  write2('short_details.csv',rows);write2('short.csv',summary)
  (E/'short_ci.json').write_text(json.dumps(ci,indent=2))
def write2(f,rows):
 with (E/f).open('w',newline='',encoding='utf-8-sig') as file:
  w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def long():
 gt=np.load(E/'long_gt.npz');starts=gt['starts']
 rows=[];summary=[];ci={}
 for n in names:
  path=E/f'long_{n}_old.npz'
  if not path.exists():continue
  sel=gt['sel'] if n=='k6_space' else np.arange(len(gt['gt']))
  for mode,x in dict(np.load(path)).items():
   for alt in (0,1):
    r=[]
    for i,win in zip(sel,x):
     u,v=[fuse(win,starts,f,alt) for f in (0,30)]
     stability=report(u[30:],v)
     for off,p in [(0,u),(30,v)]:
      g=gt['gt'][i,off:].copy();g[:,:3]-=g[0,:3].copy()
      r.append(dict(id=gt['ids'][i],model=n,mode=mode,stride=alt,offset=off,stability=stability['rot'],stable_mm=stability['step_depth_mm'],**item(g,p)))
    if not alt:ref=r
    elif mode=='old':ci[n]=confidence(r,ref)
    summary.append(dict(model=n,mode=mode,stride=alt,**aggregate(r)));rows+=r
    if mode=='old':print(n,mode,alt,' '.join(f'{summary[-1][k]:.2f}' for k in ['rot','mm','step_mm','dir','fp','recall','precision','time_ms','stability','stable_mm']))
 if rows:
  write2('long_details.csv',rows);write2('long.csv',summary)
  (E/'long_ci.json').write_text(json.dumps(ci,indent=2))
if __name__=='__main__':short();long()
