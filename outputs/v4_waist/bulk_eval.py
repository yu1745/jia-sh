from bulk_train import *
import csv
h=folder/'held'
def run():
 rows=[np.load(h/f'{i}.npz') for i in range(64)]
 xx=torch.stack([torch.from_numpy(r['x']) for r in rows])
 yy=np.stack([r['y'] for r in rows])
 ids=data['ids'][test];un,idx=np.unique(ids,return_inverse=True)
 weight=np.random.default_rng(42).multinomial(len(un),np.ones(len(un))/len(un),size=2000)[:,idx]
 def f1(p):
  g=t[test];a=abs(g)>=.35;b=abs(p)>=.35
  c=a&b&(p*g>0)
  return 2*(weight@c.sum(1))/(weight@(a.sum(1)+b.sum(1))).clip(1)
 baseline=f1(np.load(path/'0_0.npy'))
 results={}
 for f in sorted(path.glob('*_*.pt')):
  tag=f.stem;m=ActionOnly()
  m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
  p=infer(m.cuda().eval(),xx)
  r=metrics(p,yy)
  d=f1(np.load(f.with_suffix('.npy')))-baseline
  results[tag]=dict(synthetic=r,deltaF1=np.percentile(d,[2.5,97.5]).tolist())
  print(tag,round(r['f1'],3),np.round(results[tag]['deltaF1'],3))
 (path/'independent.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
