from joint_train import *
import csv
@torch.inference_mode()
def run():
 jobs=json.loads((O/'distill/full.json').read_text())
 assert len(jobs)==65 and np.array_equal(np.load(P/'rgb.npz')['test_ids'],[c['id'] for c in jobs])
 clean=loadset('test')
 base=head().eval();mix=head('joint/mix').eval();final=head('joint/e2e').eval()
 model=create('long').eval()
 ck=torch.load(D/'e2e/encoder.pt',weights_only=True,map_location='cpu')
 model.load_state_dict(ck['state'])
 heads={'large':base,'mixed':mix,'joint':final}
 allscores={k:{} for k in heads}
 gold=load('gold')
 for name,h in heads.items():
  allscores[name]['vmd']=per_clip(h,clean)
  allscores[name]['gold']=per_clip(h,gold)
 cos={};out={}
 for tag in ['full','full02','full04']:
  old=load(tag)
  def video(c):
   if tag=='full':return np.load(W/f"distill/full/{c['id']}.npy")
   return packed(np.load(Q/f"held/{c['id']}_{tag[-2:]}.npy"))
  preds=[]
  for i in range(0,len(jobs),4):
   x=torch.from_numpy(np.stack([video(c) for c in jobs[i:i+4]]))
   preds.append(predict(model,x))
  z=torch.cat(preds).flatten(0,1).half().float()
  out[tag]=z.cpu().numpy()
  cos[tag]=[(q*gold[0]).sum(-1).mean().item() for q in (old[0],z)]
  for name,h in heads.items():
   allscores[name][tag]=per_clip(h,(z,*old[1:]) if name=='joint' else old)
  print(tag,cos[tag],flush=True)
 np.savez(D/'predictions.npz',**out)
 report={'cosine':cos}
 rows=[];draw=np.random.default_rng(42).integers(65,size=(10000,65))
 for name,s in allscores.items():
  s['unseen']=np.mean([s['full'+a] for a in ('02','04')],axis=0)
  s['video']=(s['full']+2*s['unseen'])/3
  report[name]={}
  for k,a in s.items():
   assert np.isfinite(a).all()
   report[name][k]=dict(zip(keys,a.mean(0)))
   rows.append([name,k,*a.mean(0)])
   if k in ['vmd','video','unseen']:print(name,k,a.mean(0).round(4))
  for ref in ['large','mixed']:
   if name==ref or name=='large':continue
   delta=s['video']-allscores[ref]['video']
   ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
   report[name]['vs_'+ref]={k:dict(delta=a,ci95=b.tolist()) for k,a,b in zip(keys,delta.mean(0),ci.T)}
 before=json.loads((H/'ablation.json').read_text())['large']['video']
 assert np.allclose([before[k] for k in keys],allscores['large']['video'].mean(0),atol=.0002)
 for tag in ['mix','e2e']:
  a=torch.load(D/tag/'decoder.pt',map_location='cpu',weights_only=True)
  report[tag+'_step']=a['step']
  if tag=='e2e':assert ck['step']==a['step']
 (D/'results.json').write_text(json.dumps(report,indent=2))
 with (D/'results.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','domain',*keys]);w.writerows(rows)
if __name__=='__main__':run()
