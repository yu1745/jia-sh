from tune_high import *
from rgbdata import create,encode
from predict_real import project
def restore():
 core,v,h=init()
 ck=torch.load(R/'best.pt',map_location='cpu',weights_only=True)
 miss=core.load_state_dict(ck['tail'],strict=False)
 assert not miss.unexpected_keys and set(ck['tail'])=={k for k,p in core.named_parameters() if p.requires_grad}
 v.load_state_dict(ck['adapter']);h.load_state_dict(ck['decoder'])
 return core.eval(),v.eval(),h.eval()
@torch.no_grad()
def window(models,x):
 core,v,h=models
 assert x.shape==(240,384,224,3) and x.dtype==np.uint8
 z=v(high_features(core,prefix(core,prepare(x))))
 p,r=h(z)
 from decoder import ortho
 return p[0].cpu().numpy(),ortho(r)[0].cpu().numpy(),z[0].cpu().numpy()
@torch.no_grad()
def predict_rgb(models,x,stride=12):
 if x.shape[1:]==(384,216,3):x=np.pad(x,((0,0),(0,0),(4,4),(0,0)),constant_values=127)
 n=len(x);assert n>=240 and 0<stride<240
 starts=np.unique(np.r_[np.arange(0,n-239,stride),n-240])
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 rot=np.zeros((n,3,3));v=np.zeros((n,3));tot=np.zeros(n);cnt=np.zeros(n)
 for k in starts:
  p,r,_=window(models,x[k:k+240])
  rot[k:k+240]+=r*w[:,None,None];tot[k:k+240]+=w
  v[k+1:k+240]+=np.diff(p,axis=0)*w[1:,None];cnt[k+1:k+240]+=w[1:]
 v[1:]/=cnt[1:,None]
 return project(v.cumsum(0),rot/tot[:,None,None])
@torch.no_grad()
def run():
 models=restore()
 core,v,h=models
 frozen,original,oldh=init();frozen.eval();original.eval();oldh.eval()
 pre=head('joint/e2e').eval()
 net=create('long').eval()
 net.load_state_dict(torch.load(D/'e2e/encoder.pt',map_location='cpu',weights_only=True)['state'])
 cs=plan();tags=['full','full02','full04']
 jobs=sum([cs[k] for k in tags],[])
 vectors={k:np.empty((len(jobs),60,32),dtype='f') for k in ['high','fixed','resized']}
 def store(i,x):
  a=prepare(x)
  z=prefix(core,a)
  vectors['high'][i]=v(high_features(core,z))[0].cpu().numpy()
  vectors['fixed'][i]=original(high_features(frozen,z))[0].cpu().numpy()
  small=F.avg_pool2d(torch.from_numpy(x).cuda().permute(0,3,1,2).float(),2).round().byte()
  packed=small.view(60,4,3,192,112).permute(0,3,4,1,2).reshape(1,60,192,112,12)
  vectors['resized'][i]=encode(net,packed)[0].cpu().numpy()
  if i==0:
   a=predict_rgb(models,x)
   assert a.shape==(240,11) and np.isfinite(a).all()
  if i%20==0:print('test',i,flush=True)
 print(render(jobs,store))
 np.savez(R/'vectors.npz',**vectors)
 gold=load('gold')
 sets={'resnet':pre,'resized':pre,'low':oldh,'fixed':oldh,'high':h}
 output={name:{} for name in sets}
 refs={'low':np.load(J/'predictions.npz'),'resnet':np.load(D/'predictions.npz')}
 cols=keys+['cosine']
 for k,tag in enumerate(tags):
  for name,model in sets.items():
   arr=refs[name][tag] if name in refs else vectors[name][65*k:65*(k+1)]
   z=torch.from_numpy(arr).cuda().reshape(-1,32).half().float()
   stats=per_clip(model,(z,*gold[1:]))
   cos=(z*gold[0]).sum(-1).view(65,60).mean(1).cpu().numpy()
   output[name][tag]=np.column_stack([stats,cos])
 report={'step':torch.load(R/'best.pt',map_location='cpu',weights_only=True)['step']}
 with (R/'details.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','domain','id',*cols])
  for name,sc in output.items():
   sc['unseen']=(sc['full02']+sc['full04'])/2
   sc['video']=(sc['full']+2*sc['unseen'])/3
   report[name]={}
   for k,a in sc.items():
    assert np.isfinite(a).all()
    report[name][k]=dict(zip(cols,a.mean(0)))
    for c,row in zip(cs['full'],a):w.writerow([name,k,c['id'],*row])
    if k=='video':print(name,a.mean(0).round(5),flush=True)
 draw=np.random.default_rng(42).integers(65,size=(10000,65))
 for name in ('resnet','low','resized','fixed'):
  delta=output['high']['video']-output[name]['video']
  ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
  report['vs_'+name]={k:dict(delta=a,ci95=b.tolist(),lower=int((delta[:,i]<0).sum())) for i,(k,a,b) in enumerate(zip(cols,delta.mean(0),ci.T))}
 prior=json.loads((J/'results.json').read_text())
 for k,n in [('resnet','resnet'),('low','vjepa')]:
  assert np.allclose(list(report[k]['video'].values()),list(prior[n]['video'].values()),atol=.001)
 (R/'results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
