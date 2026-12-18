from c_score import heading,cmix
from dual_train import *
class ActionOnly(Model):
 def forward(self,x,hide=None):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   raw=(x.float()-self.mean)*self.inv
   if hide is not None:raw=raw.masked_fill(hide[:,:,None,None],0)
   h=self.spatial(raw)
   if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
   z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
   return self.actions(z).reshape(-1,240,38).float()
def compact(y):
 return np.concatenate([y[...,:34],y[...,40:48]],-1).astype('f')
def targets():
 y=compact(labels(data))
 g=np.deg2rad(heading(np.load(P/'all.npz')['angles'][data['source_rows']]))
 y[:,:,32:34]=np.stack([np.sin(g),np.cos(g)],-1)
 # Reproduce camera angles for the stationary procedural roots in dual_synth.py.
 rng=np.random.default_rng(411)
 s=[]
 for i in range(24):
  rng.choice([9,13,16,24,22,23]);rng.uniform(.85,1.65);rng.random()
  if i%4!=2:rng.random()
  rng.uniform(.02,.13);theta=rng.uniform(-2.9,2.9)
  a=compact(np.load(store/f'y{i}.npy'))
  uv=[-np.sin(theta),np.cos(theta)]
  assert np.linalg.norm(a[:,32:34].mean(0)-uv)<.12,i
  a[:,32:34]=uv;s.append(a)
 return y,s
def objective_only(q,g):
 assert g.shape[-1]==42
 a=((q[:,:,:32]-g[:,:,:32]).square()*(1+3*g[:,:,:32].abs())).mean()
 b=((q[:,:,34:]-g[:,:,34:38]).square()*(1+5*g[:,:,34:38].abs())*g[:,:,38:]).mean()
 return 2*(a+.25*b)+.35*(q[:,:,32:34]-g[:,:,32:34]).square().mean()
def train(tag,y,s):
 m=ActionOnly()
 m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt',map_location='cpu',weights_only=True))
 m.mix=torch.tensor(cmix)
 m.cuda().train()
 m.restore.requires_grad_(False)
 opt=torch.optim.AdamW(m.parameters(),lr=4e-5,weight_decay=.025,fused=True)
 torch.manual_seed(234);loss=[]
 for j,i in enumerate(tr):
  opt.zero_grad(set_to_none=True)
  syn=tag=='D_synth' and j%4==3
  x=load(None,f's{j//4}' if syn else i,0)
  g=torch.from_numpy(s[j//4] if syn else y[i]).cuda()[None]
  mask=(torch.rand(1,30,device='cuda')<.12).repeat_interleave(2,dim=1)
  q=m(x,mask)
  l=objective_only(q,g)
  l.backward()
  assert all(p.grad is None for p in m.restore.parameters())
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step();loss.append(l.item())
  if j%24==23:print(tag,j+1,np.mean(loss[-24:]),flush=True)
 torch.save(dict(model=m.state_dict(),mix=torch.tensor(cmix),loss=loss),dest/f'{tag}.pt')
 return m.eval()
@torch.no_grad()
def predict(models):
 e=reproduce.core()
 ids=[*test,*[f's{i}' for i in range(32,40)],*[f'r{i}' for i in range(10)]]
 result={k:[] for k in models}
 for j,i in enumerate(ids):
  x=feat(e,i)
  for tag,m in models.items():result[tag].append(m(x).cpu())
  if j%50==0:print(j,flush=True)
 for tag,v in result.items():torch.save(torch.cat(v),dest/f'{tag}_pred.pt')
if __name__=='__main__':
 y,s=targets()
 predict({tag:train(tag,y,s) for tag in ['D','D_synth']})
