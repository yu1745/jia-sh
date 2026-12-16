from train_video import *
from decoder import Decoder
@torch.inference_mode()
def run():
 prior=np.load(D/'predictions.npz')
 old=head('joint/e2e').eval()
 ck=torch.load(J/'joint.pt',map_location='cpu',weights_only=True)
 model=Adapter().cuda().to(memory_format=torch.channels_last)
 model.load_state_dict(ck['adapter']);model.eval()
 h=Decoder(288,6).cuda();h.load_state_dict(ck['decoder']);h.eval()
 gold=load('gold')
 scores={'resnet':{},'vjepa':{}};vectors={}
 cols=keys+['cosine']
 for k in ['full','full02','full04']:
  pred=infer(model,data(k)).flatten(0,1).half().float()
  vectors[k]=pred.cpu().numpy()
  for name,z,m in [('resnet',torch.from_numpy(prior[k]).cuda().float(),old),('vjepa',pred,h)]:
   stats=per_clip(m,(z,*gold[1:]))
   cos=(z*gold[0]).sum(-1).view(65,60).mean(1).cpu().numpy()
   scores[name][k]=np.column_stack([stats,cos])
 report={'step':ck['step']}
 for name,s in scores.items():
  s['unseen']=(s['full02']+s['full04'])/2
  s['video']=(s['full']+2*s['unseen'])/3
  report[name]={}
  for k,a in s.items():
   assert np.isfinite(a).all()
   report[name][k]=dict(zip(cols,a.mean(0)))
   print(name,k,a.mean(0).round(5))
 prev=json.loads((D/'results.json').read_text())['joint']['video']
 assert np.allclose([prev[k] for k in keys],scores['resnet']['video'].mean(0)[:6],atol=.001)
 draw=np.random.default_rng(42).integers(65,size=(10000,65))
 delta=scores['vjepa']['video']-scores['resnet']['video']
 ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
 report['delta']={k:dict(delta=a,ci95=b.tolist(),lower=int((delta[:,i]<0).sum())) for i,(k,a,b) in enumerate(zip(cols,delta.mean(0),ci.T))}
 (J/'results.json').write_text(json.dumps(report,indent=2))
 np.savez(J/'predictions.npz',**vectors)
 with (J/'details.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','domain','id',*cols])
  for name,s in scores.items():
   for k,a in s.items():
    for row,c in zip(a,plan_jobs):w.writerow([name,k,c['id'],*row])
if __name__=='__main__':
 plan_jobs=plan()['full']
 run()
