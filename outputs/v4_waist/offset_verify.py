"""Paired counterfactual: turn the trained level head off without changing checkpoints."""
from pair_report import P,metrics,boot,load,np,json,variants
from restart_labels import ix,C
from restart_heads import model
import torch
F=P/'offsets'
@torch.inference_mode()
def run():
 v={}
 for k in variants:
  for i in [11,23,37]:
   m=model(k)
   m.load_state_dict(torch.load(F/f'{k}_{i}.pt',map_location='cpu',weights_only=True))
   v[k,i]=m.eval().cuda()
 raw=[];largest=0
 for n in range(0,159,8):
  x=torch.from_numpy(np.stack([np.load(C/'B20'/f'{i}.npy') for i in ix[n:min(159,n+8)]])).cuda()
  group=[]
  for (k,i),m in v.items():
   pred=m(x).cpu().numpy()
   largest=max(largest,float(abs(pred-load(k,i)['test'][n:n+len(x)]).max()))
   if k=='calibrate':
    m.variant=None;group.append(m(x).cpu().numpy());m.variant=k
  raw.append(np.mean(group,0))
 assert largest<.0002,largest
 a=np.concatenate(raw)
 b=np.mean([load('calibrate',i)['test'] for i in [11,23,37]],0)
 l,r=boot(a),boot(b)
 result=dict(max_error=largest,off=metrics(a),on=metrics(b),ci={k:np.percentile(r[k]-l[k],[2.5,97.5]).tolist() for k in l})
 (F/'calibration_check.json').write_text(json.dumps(result,default=float,indent=2))
 for k in ['offset','dynamic','gain','f1','strong','level_error']:
  print(k,result['off'][k],result['on'][k],result['ci'][k])
if __name__=='__main__':run()
