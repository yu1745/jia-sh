from eval_stride import *
def additional():
 cs=plan();t=teacher_tokens(cs['train']+cs['dev'])
 y=torch.tensor(np.stack([truth(c) for c in cs['train']+cs['dev']]),device='cuda')
 old=json.loads((A/'results.json').read_text())
 out={}
 for k in (1,3):
  x=arrays(range(237,237+N),k);v=arrays(range(42),k).cuda()
  fit(k,'mean_z',x,y[:N],t[:N],(v,y[N:],t[N:]))
  del x,v
  model,_,step=restore_head(key(k,'mean_z'))
  a=np.load(W/'axes32/rgb.npz')
  gt=torch.from_numpy(a['test']).cuda();gold=load('gold')[0].view(65,60,32)
  score=np.mean([check(model,arrays(range(42+65*i,107+65*i),k),gt,gold) for i in range(3)],axis=0)
  rows=list(csv.DictReader((A/'details.csv').open()))
  ref=np.array([[float(r[c]) for c in cols] for r in rows if r['domain']=='video' and r['name']==key(k,'mean')])
  delta=score-ref;draw=np.random.default_rng(42).integers(65,size=(10000,65))
  ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
  out[str(k)]=dict(step=step,metrics=dict(zip(cols,score.astype(float).mean(0))),delta=dict(zip(cols,delta.mean(0))),ci95=dict(zip(cols,ci.T.tolist())))
  print(k,step,score.mean(0),delta.mean(0),ci[:,4],flush=True)
  (A/'extra.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):additional()
