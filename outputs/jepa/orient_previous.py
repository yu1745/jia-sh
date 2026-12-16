from orient_eval import *
def compare_original():
 a=dict(np.load(J/'audit/synthetic.npz'))
 g=labels()[D:].numpy();eg=event_rows(g)
 out=[];ci={};w=np.random.default_rng(42).integers(65,size=(10000,65))
 weights=np.stack([np.bincount(i,minlength=65) for i in w])
 group={}
 for n in ('resnet','k6_space','A','C'):
  mats=[np.concatenate([a[n+str(i)] for i in range(3)])[:,:,3:].reshape(-1,240,3,3)] if n in ('resnet','k6_space') else [np.load(O/f'{n}{s}.npy') for s in seeds]
  rows=[];boot=[]
  for mat in mats:
   z=details(g,mat,eg);rows.append(agg(z,np.arange(195)))
   keys=list(z);v=weights@np.stack([z[key].reshape(3,65).sum(0) for key in keys],axis=1)
   boot.append(metrics(dict(count=195,**dict(zip(keys,v.T)))))
  group[n]={k:np.mean([b[k] for b in boot],0) for k in rows[0]}
  out.append(dict(model=n,**{k:np.mean([r[k] for r in rows]) for k in rows[0]}))
 for n in ('resnet','k6_space'):
  for k in ('A','C'):
   ci[k+'-'+n]={f:np.quantile(group[k][f]-group[n][f],[.025,.975]).tolist() for f in group[n]}
 (O/'previous_ci.json').write_text(json.dumps(ci,indent=2))
 save('previous.csv',out)
if __name__=='__main__':compare_original()
