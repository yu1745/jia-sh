"""Compare intermediate features on the 53 held-out motions. No parameter updates."""
from restart_heads import model
from restart_labels import D,C,ix,np,json
import torch
P=D/'paired';F=P/'features'
@torch.inference_mode()
def run():
 states={}
 for k in ['augment','pre','pre_var','late','late_var']:
  for seed in [11,23,37]:
   m=model('open')
   p=(P if k=='augment' else F)/f'{k}_{seed}.pt'
   m.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
   states[k,seed]=m.eval().cuda()
 obs={k:[] for k in states}
 for start in range(0,159,8):
  x=torch.from_numpy(np.stack([np.load(C/'B20'/f'{i}.npy') for i in ix[start:min(159,start+8)]])).cuda()
  for k,m in states.items():
   a=m(x,feature='pre')
   b=m.net[:-1](a.transpose(1,2)).transpose(1,2)
   obs[k].append(torch.stack([a,b]).cpu())
 out={}
 for (name,seed),parts in obs.items():
  for layer,h in zip(['pre','late'],torch.cat(parts,dim=1)):
   h=h.view(3,53,60,128)
   sd=h.std(2,unbiased=False)
   v=h-h.mean(2,keepdim=True)
   ratio=(v-v.mean(0,keepdim=True)).square().mean()/v.square().mean()
   # Effective rank of the within-clip covariance detects redundant channels.
   a=v.reshape(-1,128).double()
   eig=torch.linalg.eigvalsh(a.T@a).clamp(min=1e-12)
   p=eig/eig.sum()
   out.setdefault(name,{}).setdefault(layer,[]).append(dict(sd=sd.mean().item(),
     shortfall=(.35-sd).relu().mean().item(),relative_error=ratio.item(),
     rank=(-(p*p.log()).sum()).exp().item()))
 for k,levels in out.items():
  for layer,seq in levels.items():print(k,layer,{j:round(np.mean([z[j] for z in seq]).item(),4) for j in seq[0]})
 (F/'hidden.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
