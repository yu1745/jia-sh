from rgbdata import load
from decoder import *
import csv
keys=['rotation_deg','over90_pct','x_mm','y_mm','depth_mm','norm_mae']
@torch.no_grad()
def per_clip(model,d):
 rows=[]
 for ids in d[2].split(128):
  x,p,r=batch(d,ids)
  q,a=model(x)
  err=angle(ortho(a),r)
  rows.append(torch.column_stack([err.mean(1),(err>90).float().mean(1)*100,(q-p).abs().mean(1)*1000,(normed(p)-normed(q)).abs().mean((1,2))]))
 return torch.cat(rows).cpu().numpy().astype(float)
def run():
 groups={'baseline':H,**{k:H/k for k in ['long','large','visual']}}
 tests={k:load(k) for k in ['gold','full','full02','full04']}
 tests['vmd']=loadset('test')
 out={};details={};table=[]
 for name,d in groups.items():
  if not (d/'training.json').exists():continue
  ck=torch.load(d/'decoder.pt',map_location='cpu',weights_only=True)
  m=Decoder(ck.get('width',192),ck.get('layers',4)).cuda().eval()
  m.load_state_dict(ck['state'])
  scores={k:per_clip(m,ds) for k,ds in tests.items()}
  scores['unseen']=np.mean([scores['full'+a] for a in ['02','04']],axis=0)
  scores['video']=(scores['full']+2*scores['unseen'])/3
  report=json.loads((d/'training.json').read_text())
  assert report['best']==ck['step']
  assert np.allclose(scores['vmd'].mean(0),[report['test'][k] for k in keys],rtol=.0002,atol=.0002)
  out[name]=dict(step=ck['step'],parameters=sum(a.numel() for a in m.parameters()))
  details[name]=scores
  for k,s in scores.items():
   out[name][k]=dict(zip(keys,s.mean(0)))
   table.append([name,ck['step'],k,*s.mean(0)])
   if k in ['vmd','video','gold']:print(name,ck['step'],k,s.mean(0).round(4))
 rng=np.random.default_rng(42)
 draw=rng.integers(65,size=(10000,65))
 for name,s in details.items():
  for base in ['baseline','long']:
   if base not in details or base==name:continue
   delta=s['video']-details[base]['video']
   ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
   out[name]['video_delta_vs_'+base]={k:dict(delta=a,ci95=b.tolist()) for k,a,b in zip(keys,delta.mean(0),ci.T)}
 with (H/'ablation.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['model','step','domain',*keys]);w.writerows(table)
 (H/'ablation.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
