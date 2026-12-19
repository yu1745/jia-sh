from generate import *
y=np.array([r['y'] for r in plan()])[1080:]
seeds=[i for i in [11,23,37] if (out/f'history{i}.json').exists()]
def evaluate(v,t):
 changed=t[1::2]>t[::2]
 diff=v[1::2]-v[::2]
 truth=t[1::2]-t[::2]
 a=t[1::2];p=v[1::2];active=a>0
 err=abs(p-a)
 return dict(mae=err.mean(),per_action=err.mean(0).tolist(),on_error=err[active].mean(),
   off_error=p[~active].mean(),retention=p[active].mean()/a[active].mean(),
   recall=(p[active]>=.25).mean(),fp=(p[~active]>=.25).mean(),
   f1=2*((p>=.25)&active).sum()/((p>=.25).sum()+active.sum()),
   hip_on=p[:,0][active[:,0]].mean()/a[:,0][active[:,0]].mean(),
   hip_off=p[:,0][~active[:,0]].mean(),
   effect=diff[changed].mean()/truth[changed].mean(),spill=abs(diff[~changed]).mean(),
   intervention_error=abs(diff[changed]-truth[changed]).mean(),
   per_effect=[float(diff[changed[:,i],i].mean()/truth[changed[:,i],i].mean()) for i in range(5)],
   identify=(diff.argmax(1)==changed.argmax(1)).mean())
def run():
 print('seeds',seeds);assert seeds
 results={};scores={}
 for key in 'ABCD':
  vals=np.stack([np.load(out/f'pred{i}.npz')[key] for i in seeds])
  scores[key]=np.mean([min(a[1] for a in json.loads((out/f'history{i}.json').read_text())[key]) for i in seeds])
  results[key]={}
  for label,s in [('seen',slice(0,240)),('new',slice(240,480))]:
   r=evaluate(vals.mean(0)[s],y[s]);r['seed_mae']=[evaluate(v[s],y[s])['mae'] for v in vals]
   results[key][label]=r
   print(key,label,*[round(r[f],4) for f in ['mae','on_error','off_error','retention','f1','effect','spill','identify','hip_on','hip_off']],np.round(r['per_action'],3),np.round(r['seed_mae'],3))
 print('dev',scores)
 if len(seeds)==3:
  # Camera and appearance are shared by six pairs; resample the whole block.
  rng=np.random.default_rng(42)
  extra={}
  for label,s in [('seen',slice(0,240)),('new',slice(240,480))]:
   t=y[s];mask=t[1::2]>t[::2]
   rows={};subsets={}
   for k in 'ABCD':
    p=np.mean([np.load(out/f'pred{i}.npz')[k] for i in seeds],axis=0)[s]
    d=abs(p[1::2]-t[1::2])
    spill=abs(p[1::2]-p[::2])[~mask].reshape(-1,4)
    rows[k]=np.stack([d.mean(1),spill.mean(1),d[:,0]],1).reshape(20,6,3).mean(1)
    both=(t[1::2,3]>0)&(t[1::2,4]>0)
    chest=(t[1::2,3]==0)&(t[1::2,4]>0)
    subsets[k]={name:dict(n=int(ix.sum()),chest_mae=float(d[ix,4].mean()),bend_mae=float(d[ix,3].mean())) for name,ix in [('chest_bend',both),('chest_no_bend',chest)]}
   w=rng.multinomial(20,np.ones(20)/20,size=5000)/20
   intervals={k:np.percentile(w@(rows['D']-rows[k]),[2.5,97.5],axis=0).T.tolist() for k in 'ABC'}
   extra[label]=dict(ci_D_minus=intervals,subsets=subsets)
  (out/'results.json').write_text(json.dumps(dict(metrics=results,dev=scores,choice=min(scores,key=scores.get),diagnostics=extra),indent=2,default=float))
if __name__=='__main__':run()
