from pure import *
from compare import metrics,paired
names='cosine exact_time near_time global_exact clip_top1'.split()
@torch.no_grad()
def run():
 t=teacher()
 prior=student(False);prior.load_state_dict(torch.load(R/'student.pt',weights_only=True,map_location='cpu')['state']);prior.eval()
 models={'prior':prior,'warm':create('warm').eval(),'long':create('long').eval()}
 report={};out={};saved={}
 def bench(key,x,y):
  preds=[]
  for tag,m in models.items():
   p=torch.cat([encode(m,v.cuda()) for v in x.split(4)])
   preds.append(metrics(p,y))
   saved[key+'_'+tag]=p.cpu().half().numpy()
  out[key]=np.stack(preds)
  print(key,len(x),out[key].mean(1)[:,:2],flush=True)
 x,y,cs=dataset_rgb('test',4)
 bench('short',x,t(y.cuda())[:,17:42])
 del x
 for k,(x,y,cs) in paired():
  bench(k,x,t(y.cuda())[:,17:42])
 del x
 out['short_seen']=np.mean([out[i] for i in ['01','07','08']],axis=0)
 out['short_unseen']=np.mean([out[i] for i in ['02','04']],axis=0)
 jobs=json.loads((R/'full.json').read_text())
 q=t(targets([dict(c,start=c['start']+68) for c in jobs]).cuda())
 x=torch.from_numpy(np.stack([np.load(W/f"distill/full/{c['id']}.npy") for c in jobs]))
 bench('full',x,q);del x
 assert np.max(abs(saved['full_prior'].astype(float)-np.load(R/'full_vectors.npz')['student']))<.01
 keep=[i for i,c in enumerate(jobs) if all((Q/f"held/{c['id']}_{a}.npy").exists() for a in ('02','04'))]
 for a in ['02','04']:
  x=torch.from_numpy(np.stack([packed(np.load(Q/f"held/{jobs[i]['id']}_{a}.npy")) for i in keep]))
  bench('full'+a,x,q[keep]);del x
 out['full_unseen']=np.mean([out['full'+a] for a in ['02','04']],axis=0)
 for k,v in out.items():
  report[k]={method:dict(zip(names,row.tolist())) for method,row in zip(models,v.mean(1))}
  report[k]['count']=v.shape[1]
  if k.startswith('full') or k=='short_unseen':
   draw=np.random.default_rng(98).integers(v.shape[1],size=(4000,v.shape[1]))
   for label,idx in [('prior',0),('warm',1)]:
    ci=np.quantile((v[2]-v[idx])[draw].mean(1),[.025,.975],axis=0)
    report[k]['delta_vs_'+label]=dict(zip(names,ci.T.tolist()))
  print(k,report[k]['long']['cosine'])
 atomic(ROOT/'results.json',report)
 np.savez_compressed(Q/'predictions.npz',**saved)
if __name__=='__main__':run()
