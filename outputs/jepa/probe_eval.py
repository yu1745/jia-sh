from audit_metrics import *
from functools import lru_cache
J=B.parent;L=J/'probe';U=W/'jepa/probe'
parts=['native','grid','map','pre','hidden','ln','linear','token','null','joint','pca32','adapt','fresh','axial','ordered']
seeds=[203,517,941]
gt=np.load(W/'jepa/followup/targets.npy')[-195:]
old=dict(np.load(B/'synthetic.npz'));ids=old['ids']
assert np.array_equal(gt,np.tile(old['truth'],(3,1,1)))
ev=[events(g) for g in gt]
def save(f,rows):
 with (L/f).open('w',newline='',encoding='utf-8-sig') as file:
  w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def angles(v):
 # Convert the predictions to the convention used by the event evaluator.
 p=np.zeros((*v.shape[:2],12),float)
 a=np.arctan2(v[...,0],v[...,1])
 p[...,5]=-np.sin(a);p[...,11]=np.cos(a);p[...,2]=-v[...,2]
 return p
def detail(p):
 assert p.shape==gt.shape and np.isfinite(p).all()
 err=np.abs((yaw(gt)-yaw(p)+180)%360-180)
 ok=np.hypot(gt[...,5],gt[...,11])>=.25
 a=delta(gt)[:,:,2];v=delta(p)[:,:,2];quiet=abs(a)<=.02;mv=abs(a)>=.08
 back=(gt[...,11]<-.5)&ok
 front=(gt[...,11]>.5)&ok
 stats=dict(frames=ok.sum(1),ae=(err*ok).sum(1),severe=((err>90)&ok).sum(1),b=back.sum(1),b_err=(back&(p[...,11]>0)).sum(1),f=front.sum(1),f_err=(front&(p[...,11]<0)).sum(1),
 mm=abs(gt[...,2]-p[...,2]).mean(1)*1000,range_mm=abs(np.ptp(gt[...,2],axis=1)-np.ptp(p[...,2],axis=1))*1000,
 step_mm=abs(a-v).mean(1)*1000,amp_mm=abs(abs(a)-abs(v)).mean(1)*1000,quiet=quiet.sum(1),fp=(quiet&(abs(v)>=.08)).sum(1),mv=mv.sum(1),hit=(mv&(sign(v)==np.sign(a))).sum(1),direction=(mv&(a*v>0)).sum(1),
 reversed=(mv&(sign(v)==-np.sign(a))).sum(1),amp_moving=(mv*abs(abs(a)-abs(v))).sum(1)*1000)
 turns=[]
 for i,h in enumerate(p):
  g=ev[i];t=events(h);m=compare(g,t)
  turns.append([len(g),len(t),len(m),sum(abs(x[2]-y[2]) for x,y in m)*1000/30,sum(e[-1] for e in g),sum(min(x[-1],y[-1]) for x,y in m)])
 stats.update(dict(zip(['ng','np','tp','delay','rounds','turns'],np.array(turns).T)))
 return stats
def compute(z):
 def rate(x,y):return 100*z[x]/np.maximum(z[y],1e-8)
 return dict(yaw=z['ae']/z['frames'],over90=rate('severe','frames'),back_miss=rate('b_err','b'),front_miss=rate('f_err','f'),
 depth_mm=z['mm']/z['count'],range_mm=z['range_mm']/z['count'],step_mm=z['step_mm']/z['count'],amplitude_mm=z['amp_mm']/z['count'],
 moving_amp_mm=z['amp_moving']/np.maximum(z['mv'],1e-8),dir_pct=rate('direction','mv'),hit_pct=rate('hit','mv'),fp_pct=rate('fp','quiet'),rev_pct=rate('reversed','mv'),
 recall=rate('tp','ng'),precision=rate('tp','np'),f1=200*z['tp']/np.maximum(z['ng']+z['np'],1e-8),delay_ms=z['delay']/np.maximum(z['tp'],1e-8),circle_pct=rate('turns','rounds'))
def score(mat):return compute(dict(count=195,**{k:v.sum() for k,v in mat.items()}))
def calc():
 all_rows=[];scores=[];summary=[];bounds={};means={};raw={}
 idx=np.random.default_rng(42).integers(65,size=(10000,65))
 weights=np.stack([np.bincount(i,minlength=65) for i in idx])
 for n in names:
  ref=np.concatenate([old[n+str(i)] for i in range(3)])
  for part in ['deployed']+parts:
   group=[];byseed=[]
   for seed in ([0] if part=='deployed' else seeds):
    tag=f'{n}_{part}_{seed}';path=L/(tag+'.npz')
    if seed and not path.exists():continue
    dest=U/(tag+'_eval.npz')
    if not dest.exists() or (seed and path.stat().st_mtime>dest.stat().st_mtime):
     s=detail(angles(np.load(path)['pred'][-195:]) if seed else ref)
     np.savez(dest,**s)
    s=dict(np.load(dest));group.append(s)
    r=score(s);byseed.append(r)
    scores.append(dict(model=n,layer=part,seed=seed,**r))
    for j in range(195):all_rows.append(dict(model=n,layer=part,seed=seed,id=ids[j%65],view=j//65,**{k:v[j] for k,v in s.items()}))
   if not group:continue
   avg={k:float(np.mean([r[k] for r in byseed])) for k in byseed[0]}
   summary.append(dict(model=n,layer=part,runs=len(group),**avg))
   print(n,part,len(group),*[round(avg[k],2) for k in ['yaw','back_miss','depth_mm','amplitude_mm','dir_pct','hit_pct','fp_pct','recall','f1']],flush=True)
   if part=='deployed' or len(group)!=3:continue
   means[n,part]=avg
   bs=[]
   for mat in group:
    keys=list(mat)
    z=weights@np.stack([mat[k].reshape(3,65).sum(0) for k in keys],axis=1)
    bs.append(compute(dict(count=195,**dict(zip(keys,z.T)))))
   raw[n,part]={k:np.mean([b[k] for b in bs],0) for k in avg}
  for x,y in [('token','hidden'),('hidden','pre'),('pre','map'),('map','native'),('grid','native'),('grid','map'),('axial','map'),('ordered','map'),('token','native'),('token','pre'),('ln','hidden'),('linear','ln'),('token','linear'),('joint','token'),('null','token'),('adapt','token'),('fresh','token'),('fresh','hidden'),('adapt','hidden'),('pca32','token')]:
   if (n,x) not in raw or (n,y) not in raw:continue
   bounds[n+'_'+x+'-'+y]={k:dict(diff=means[n,x][k]-means[n,y][k],ci95=np.quantile(raw[n,x][k]-raw[n,y][k],[.025,.975]).tolist()) for k in means[n,x]}
 for layer in ['map','native','pre','hidden','token','fresh']:
  x=('k6_space',layer);y=('resnet',layer)
  if x in raw and y in raw:
   bounds['cross_'+layer]={k:dict(diff=means[x][k]-means[y][k],ci95=np.quantile(raw[x][k]-raw[y][k],[.025,.975]).tolist()) for k in means[x]}
 save('by_seed.csv',scores);save('summary.csv',summary);save('details.csv',all_rows)
 (L/'differences.json').write_text(json.dumps(bounds,indent=2))
if __name__=='__main__':calc()





