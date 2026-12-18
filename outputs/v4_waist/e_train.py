from d_train import *
from pathlib import Path
cols=[13,4,35,36]
tags=['hip','bend','lumbar','push']
class Presence(ActionOnly):
 def __init__(self):
  super().__init__()
  self.binary=nn.Linear(160,16)
  nn.init.zeros_(self.binary.weight);nn.init.constant_(self.binary.bias,-1.8)
 def forward(self,x,hide=None):
  raw=(x.float()-self.mean)*self.inv
  if hide is not None:raw=raw.masked_fill(hide[:,:,None,None],0)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=self.spatial(raw)
   if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
   z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
   hidden=self.actions[:-1](z)
   q=self.actions[-1](hidden).reshape(-1,240,38).float()
  return q,self.binary(hidden.float()).reshape(-1,240,4)
def fit(tag,y,s):
 enhanced=tag.startswith('E')
 m=Presence() if enhanced else ActionOnly()
 missing,unexpected=m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt',map_location='cpu',weights_only=True),strict=False)
 assert not unexpected and len(missing)==(2 if enhanced else 0)
 m.mix=torch.tensor(cmix);m.cuda().train();m.restore.requires_grad_(False)
 groups=[dict(params=[p for k,p in m.named_parameters() if not k.startswith('binary')],lr=4e-5)]
 if enhanced:groups.append(dict(params=m.binary.parameters(),lr=.002))
 opt=torch.optim.AdamW(groups,weight_decay=.025,fused=True)
 torch.manual_seed(234);grad=torch.zeros(3,4,device='cuda')
 for j,i in enumerate(tr):
  opt.zero_grad(set_to_none=True)
  syn=tag.endswith('synth') and j%4==3
  x=load(None,f's{j//4}' if syn else i,0)
  g=torch.from_numpy(s[j//4] if syn else y[i]).cuda()[None]
  mask=(torch.rand(1,30,device='cuda')<.12).repeat_interleave(2,dim=1)
  t=g[:,:,cols];active=(t.abs()>=.35).float()
  valid=torch.cat([torch.ones_like(t[:,:,:2]),g[:,:,39:41]],2)
  if enhanced:
   q,logit=m(x,mask)
   cls=F.binary_cross_entropy_with_logits(logit,active,pos_weight=t.new_tensor([6,3,4,8]),reduction='none')
   # Additional signed conditional regression, retain the original dense supervision.
   reg=(q[:,:,cols]-t).square()*active
   l=objective_only(q,g)+.08*(cls*valid).mean()+.8*(reg*valid).mean()
  else:
   q=m(x,mask);l=objective_only(q,g)
  q.retain_grad();l.backward()
  v=q.grad[:,:,cols].abs()
  grad+=torch.stack([active*valid,v*active,v]).sum((1,2))
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step()
 print(tag,grad.cpu().tolist(),flush=True)
 np.save(dest/f'{tag}_gradient.npy',grad.cpu().numpy())
 if enhanced:torch.save(m.state_dict(),dest/f'{tag}.pt')
 else:
  old=torch.load(dest/f'{tag}.pt',map_location='cpu',weights_only=True)['model']
  print('replay',max(float((old[k]-p.cpu()).abs().max()) for k,p in m.named_parameters()),flush=True)
 return m.eval()
@torch.no_grad()
def evaluate(ms):
 e=reproduce.core();out={k:[] for k in ms}
 for j,i in enumerate([*dev,*test,*[f'r{n}' for n in range(10)]]):
  x=feat(e,i)
  for tag,m in ms.items():
   r=m(x)
   out[tag].append((torch.cat(r,-1) if isinstance(r,tuple) else r).cpu())
  if j%40==0:print(j,flush=True)
 for k,v in out.items():np.save(dest/f'{k}_scores.npy',torch.cat(v).numpy())
if __name__=='__main__':
 y,s=targets()
 evaluate({k:fit(k,y,s) for k in ['D','D_synth','E','E_synth']})
