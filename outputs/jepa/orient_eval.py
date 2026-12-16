from orient_train import *
from audit_metrics import events,compare
import csv
def save(f,rows):
 with (O/f).open('w',newline='',encoding='utf-8-sig') as file:
  w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def load(k,s):
 m=Orient(k)
 m.load_state_dict(torch.load(O/f'{k}{s}.pt',map_location='cpu',weights_only=True))
 return m.eval().cuda()
def angles(r):
 roll=np.arctan2(r[...,1,0],r[...,1,1])
 pitch=np.arcsin(r[...,1,2].clip(-1,1))
 yaw=-np.arctan2(r[...,0,2],r[...,2,2])
 return np.rad2deg(np.stack([roll,pitch,yaw],-1))
def event_rows(r):
 return [events(np.c_[np.zeros((240,3)),a.reshape(240,9)]) for a in r]
def details(gt,pr,eg):
 assert np.isfinite(pr).all() and np.max(np.abs(np.linalg.det(pr)-1))<.001
 e=np.rad2deg(np.arccos(np.clip(((pr*gt).sum((-2,-1))-1)*.5,-1,1)))
 ea=np.abs((angles(pr)-angles(gt)+180)%360-180)
 sl=slice(30,None)
 a=ea[:,sl]
 ok=np.hypot(gt[:,sl,0,2],gt[:,sl,2,2])>=.25
 b=(gt[:,sl,2,2]<-.5)
 f=(gt[:,sl,2,2]>.5)
 h=pr[:,sl,2,2]
 out=dict(rot=e[:,sl].mean(1),whole=e.mean(1),severe=(e[:,sl]>90).mean(1)*100,first=e[:,:30].mean(1),rollsum=(a[...,0]*ok).sum(1),pitch=a[...,1].mean(1),yawsum=(a[...,2]*ok).sum(1),valid=ok.sum(1),backs=b.sum(1),backerr=(b&(h>0)).sum(1),fronts=f.sum(1),fronterr=(f&(h<0)).sum(1))
 counts=[]
 for g,t in zip(eg,event_rows(pr)):
  m=compare(g,t)
  counts.append([len(g),len(t),len(m),sum(abs(x[2]-y[2]) for x,y in m)*1000/30,sum(e[-1] for e in g),sum(min(x[-1],y[-1]) for x,y in m)])
 out.update(dict(zip(['ng','np','tp','delay','rounds','hits'],np.array(counts).T)))
 return out
def metrics(v):
 def div(n,d):return v[n]/np.maximum(v[d],1)
 return {**{k:v[k]/v['count'] for k in ('rot','whole','severe','first','pitch')},
  'yaw':div('yawsum','valid'),'roll':div('rollsum','valid'),'back':100*div('backerr','backs'),'front':100*div('fronterr','fronts'),'recall':100*div('tp','ng'),'precision':100*div('tp','np'),'f1':200*v['tp']/np.maximum(v['ng']+v['np'],1),'delay_ms':div('delay','tp'),'circle_pct':100*div('hits','rounds')}
def agg(z,ix):
 return metrics(dict(count=len(ix),**{k:v[ix].sum() for k,v in z.items()}))
@torch.inference_mode()
def bench(models,x):
 # Wall clock per independent, synchronized call, with weights and input already on GPU.
 a=x[:1].cuda();samples={k:[] for k in models};mb={}
 for k,m in models.items():
  torch.cuda.synchronize();start=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
  for _ in range(12):ortho(m(a))
  torch.cuda.synchronize();mb[k]=(torch.cuda.max_memory_allocated()-start)/2**20
 rng=np.random.default_rng(814)
 for _ in range(60):
  for k in rng.permutation(list(models)):
   t=time.perf_counter();ortho(models[k](a));torch.cuda.synchronize()
   samples[k].append((time.perf_counter()-t)*1e3)
 return {k:dict(median_ms=float(np.median(v)),p90_ms=float(np.percentile(v,90)),peak_extra_mb=mb[k]) for k,v in samples.items()}
@torch.inference_mode()
def evaluate():
 meta=json.loads((O/'selection.json').read_text())
 for seed in seeds:
  assert len({json.loads((O/f'{k}{seed}.json').read_text())['order'] for k in 'ABCD'})==1
 x=feature_rows(range(42,237))
 a=np.load(J/'audit/synthetic.npz');ids=a['ids']
 g=labels()[D:].numpy()
 assert np.array_equal(g,np.tile(a['truth'][:,:,3:].reshape(-1,240,3,3),(3,1,1,1)))
 assert len(set(ids))==65
 eg=event_rows(g)
 assert sum(map(len,eg))==99
 exact=agg(details(g,g,eg),np.arange(195))
 assert exact['rot']<.02 and exact['f1']==100 and exact['yaw']==0
 models={k:load(k,seeds[0]) for k in 'ABCD'}
 speed=bench(models,x)
 (O/'speed.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),models=speed),indent=2))
 print(speed,flush=True)
 samples=[];summary=[];rows=[];cases=[];raw={};means={};splits=[]
 w=np.random.default_rng(42).integers(65,size=(10000,65))
 weights=np.stack([np.bincount(i,minlength=65) for i in w])
 for k in 'ABCD':
  bootstrap=[];stats=[];sc=[]
  for s in seeds:
   m=load(k,s)
   dev=feature_rows(range(42))
   pv=torch.cat([ortho(m(b.cuda())) for b in dev.split(bs)])
   measured=error(pv,labels()[N:D].cuda())[:,30:].mean().item()
   assert abs(measured-meta['scores'][k]['individual'][seeds.index(s)])<.01
   pred=torch.cat([ortho(m(b.cuda())) for b in x.split(bs)]).cpu().numpy()
   np.save(O/f'{k}{s}.npy',pred)
   z=details(g,pred,eg);stats.append(z)
   s0=agg(z,np.arange(195));sc.append(s0)
   samples.append(dict(model=k,seed=s,dev=measured,**s0))
   keys=list(z)
   z0=weights@np.stack([z[key].reshape(3,65).sum(0) for key in keys],axis=1)
   bootstrap.append(metrics(dict(count=195,**dict(zip(keys,z0.T)))))
   for i in range(195):rows.append(dict(model=k,seed=s,id=ids[i%65],view=['orig','02','04'][i//65],**{key:v[i] for key,v in z.items()}))
  means[k]={key:float(np.mean([r[key] for r in sc])) for key in sc[0]}
  raw[k]={key:np.mean([r[key] for r in bootstrap],axis=0) for key in sc[0]}
  summary.append(dict(model=k,params=meta['scores'][k]['params'],dev=meta['scores'][k]['mean'],**means[k],**speed[k]))
  for split,ix in [('orig',np.arange(65)),('02',np.arange(65,130)),('04',np.arange(130,195)),('unseen',np.arange(65,195))]:
   ss=[agg(z,ix) for z in stats]
   splits.append(dict(model=k,split=split,**{key:np.mean([r[key] for r in ss]) for key in ss[0]}))
  for i,id in enumerate(ids):
   cases.append(dict(model=k,id=id,**{key:np.mean([v[key][i::65].mean() for v in stats]) for key in ('rot','whole','severe','ng','tp','np')}))
  print(k,means[k],flush=True)
 ci={}
 for p,q in [('B','A'),('C','A'),('D','A'),('C','B'),('D','B'),('D','C')]:
  ci[p+'-'+q]={key:dict(diff=means[p][key]-means[q][key],ci=np.quantile(raw[p][key]-raw[q][key],[.025,.975]).tolist()) for key in means[p]}
 (O/'paired.json').write_text(json.dumps(ci,indent=2))
 for f,t in [('summary',summary),('details',rows),('seeds',samples),('cases',cases),('views',splits)]:save(f+'.csv',t)
if __name__=='__main__':evaluate()
