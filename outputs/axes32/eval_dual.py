from dual import *
import csv
@torch.inference_mode()
def run():
 v,m=restore()
 base=head('joint/e2e').eval()
 control=create('long').eval()
 control.load_state_dict(torch.load(D/'e2e/encoder.pt',map_location='cpu',weights_only=True)['state'])
 jobs=json.loads((O/'distill/full.json').read_text())
 assert len(jobs)==65 and np.array_equal(np.load(P/'rgb.npz')['test_ids'],[c['id'] for c in jobs])
 gold=load('gold')
 assert not set(np.load(P/'rgb.npz')['train_ids']) & set(c['id'] for c in jobs)
 names=['single','dual','muted','shuffled']
 scores={k:{} for k in names}
 saved={};ratios={}
 prior=np.load(D/'predictions.npz')
 for tag in ['full','full02','full04']:
  def video(c):
   if tag=='full':return np.load(W/f"distill/full/{c['id']}.npy")
   return packed(np.load(Q/f"held/{c['id']}_{tag[-2:]}.npy"))
  xs=[];ys=[]
  for i in range(0,len(jobs),4):
   x=torch.from_numpy(np.stack([video(c) for c in jobs[i:i+4]]))
   xs.append(predict(control,x));ys.append(embed(v,x))
  def cast(z):return torch.cat(z).flatten(0,1).half().float()
  a,b=cast(xs),cast(ys)
  print(tag,'control max diff',np.abs(a.cpu().numpy()-prior[tag]).max(),flush=True)
  assert np.allclose(a.cpu().numpy(),prior[tag],atol=.002)
  assert b.shape==(65*60,96) and torch.isfinite(b).all()
  saved[tag]=b.cpu().numpy()
  t=b[:,:32];u=b[:,32:]
  ratios[tag]=float(m.proj.free(u).square().mean().sqrt()/m.proj.token(t*5).square().mean().sqrt())
  inputs=[a,b,torch.cat([t,u*0],1),torch.cat([t,u.roll(60,0)],1)]
  for name,z in zip(names,inputs):
   y=per_clip(base if name=='single' else m,(z,*gold[1:]))
   cos=(z[:,:32]*gold[0]).sum(-1).view(65,60).mean(1).cpu().numpy()
   scores[name][tag]=np.column_stack([y,cos])
  print(tag,'ratio',ratios[tag],flush=True)
 for sc in scores.values():
  sc['unseen']=(sc['full02']+sc['full04'])/2
  sc['video']=(sc['full']+sc['full02']+sc['full04'])/3
 report={'rms_ratio':ratios,'step':torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)['step']}
 cols=keys+['cosine']
 with (OUT/'metrics.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','domain',*cols])
  for name,sc in scores.items():
   report[name]={}
   for k,x in sc.items():
    assert np.isfinite(x).all()
    report[name][k]=dict(zip(cols,x.mean(0)));w.writerow([name,k,*x.mean(0)])
    if k=='video':print(name,x.mean(0).round(5),flush=True)
 prior_report=json.loads((D/'results.json').read_text())
 assert np.allclose([prior_report['joint']['video'][k] for k in keys],scores['single']['video'].mean(0)[:6],atol=.003)
 draw=np.random.default_rng(42).integers(65,size=(10000,65))
 for ref in ['single','muted','shuffled']:
  delta=scores['dual']['video']-scores[ref]['video']
  ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
  report['dual_minus_'+ref]={k:dict(delta=a,ci95=b.tolist(),lower=int((delta[:,i]<0).sum())) for i,(k,a,b) in enumerate(zip(cols,delta.mean(0),ci.T))}
 (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
 np.savez(OUT/'vectors.npz',**saved)
 with (OUT/'by_dance.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['id','model',*cols])
  for i,c in enumerate(jobs):
   for name in names:w.writerow([c['id'],name,*scores[name]['video'][i]])
if __name__=='__main__':run()
