from report import evaluate
from expand import *
def run():
 jobs=plan()[dev_end:]
 assert all(dict(a,body=b['body'],split='new')==b for a,b in zip(jobs[:half],jobs[half:]))
 y=np.array([j['y'] for j in jobs])
 seeds=[i for i in [11,23,37] if (out/'small'/f'history{i}.json').exists()]
 assert seeds
 print('seeds',seeds)
 scores={};dev={};rows={}
 extended=(out/'long/history37.json').exists()
 for name in ['A1','D1','A','B','C','D']+(['AL','DL'] if extended else []):
  k=name[0];folder=out/'long' if name.endswith('L') else out/'small' if len(name)>1 else out
  series=np.stack([np.load(folder/f'pred{i}.npz')[k] for i in seeds])
  dev[name]=np.mean([min(a[1] for a in json.loads((folder/f'history{i}.json').read_text())[k]) for i in seeds])
  v=series.mean(0)
  gap=abs(v[1:half:2]-v[half+1::2])
  scores[name]=dict(body_gap=gap.mean(),per_body_gap=gap.mean(0).tolist())
  for label,s in [('seen',slice(None,half)),('new',slice(half,None))]:
   t=y[s];p=v[s];r=evaluate(p,t)
   r['seed_mae']=[evaluate(a[s],t)['mae'] for a in series]
   err=abs(p[1::2]-t[1::2])
   active=t[1::2]>0
   for i in [0,4]:
    sub=p[1::2,i]
    r['channel'+str(i)]=dict(active=sub[active[:,i]].mean(),target=t[1::2,i][active[:,i]].mean(),absent=sub[~active[:,i]].mean())
   for b in [True,False]:
    ids=(active[:,3]==b)&active[:,4]
    r['chest_with_bend' if b else 'chest_alone']=err[ids,4].mean()
   r['by_combo']={str(c):float(err[(active[:,list(c)]).all(1)].mean()) for c in itertools.combinations(range(5),3) if (active[:,list(c)]).all(1).any()}
   scores[name][label]=r
   if label=='new':
    same=t[1::2]==t[::2]
    spill=abs(p[1::2]-p[::2])[same].reshape(-1,4).mean(1)
    rows[name]=np.column_stack([err.mean(1),spill,err[:,0],err[:,4],gap.mean(1)]).reshape(32,6,5).mean(1)
    print(name,*np.round([dev[name],scores[name]['seen']['mae'],r['mae'],r['f1'],r['spill'],r['effect'],r['hip_on'],gap.mean()],4),np.round(r['per_action'],3),np.round(r['seed_mae'],3))
 w=np.random.default_rng(42).multinomial(32,np.ones(32)/32,size=5000)/32
 edges=[('D','A'),('D','B'),('D','C'),('D','D1'),('A','A1')]
 if extended:edges.extend([('DL','D1'),('AL','A1'),('DL','AL'),('DL','D'),('AL','A')])
 ci={l+'-'+r:np.percentile(w@(rows[l]-rows[r]),[2.5,97.5],axis=0).T.tolist() for l,r in edges}
 choice=min('ABCD',key=dev.get)
 print('dev choice',choice)
 if len(seeds)==3:
  (out/'results.json').write_text(json.dumps(dict(metrics=scores,dev=dev,choice=choice,best_overall=min(dev,key=dev.get),intervals=ci,order=['mae','spill','hip_mae','chest_mae','body_gap']),indent=2,default=float))
if __name__=='__main__':run()
