from unified_data import torch,np,dest,store,tasks
from context_fit import Head,model,nn,F
import copy,time,json
class Unified(nn.Module):
 def __init__(self,seed=11):
  super().__init__()
  spatial=model(11)
  for key in ['norm','proj','space','read']:setattr(self,key,getattr(spatial,key))
  self.q=nn.Parameter(spatial.q[:3].detach().clone())
  h=Head()
  h.load_state_dict(torch.load(dest.parent/'context8'/f'global4_{seed}.pt',map_location='cpu',weights_only=True))
  self.blocks=h.blocks
  self.pos=nn.Parameter(F.interpolate(h.pos.detach().transpose(1,2),size=30,mode='linear',align_corners=False).transpose(1,2).contiguous())
  self.normout=h.head[0]
  # One predicted value per original frame, with eight offsets per tubelet.
  self.w=nn.Parameter(h.head[1].weight[:3,None].detach().repeat(1,8,1))
  self.b=nn.Parameter(h.head[1].bias[:3,None].detach().repeat(1,8))
 def forward(self,x):
  b,t=x.shape[:2]
  f=self.proj(self.norm(x.flatten(0,1)))+self.space
  f=self.read(self.q.expand(b*t,-1,-1),f,f,need_weights=False)[0]
  z=f.reshape(b,t,3,128).transpose(1,2).flatten(0,1)+self.pos
  for layer in self.blocks:z=layer(z)
  z=self.normout(z).reshape(b,3,t,128)
  return (torch.einsum('batd,akd->batk',z,self.w)+self.b[None,:,None]).float().sigmoid().reshape(b,3,240).transpose(1,2)
@torch.no_grad()
def predict(m,x):
 m.eval()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  return torch.cat([m(z.cuda()) for z in x.split(6)])
def dataset():
 x=torch.empty((192,30,336,768),dtype=torch.float16)
 ys=[];people=[]
 for i in range(len(x)):
  path=store/f'{i}.npz'
  for _ in range(600):
   if path.exists():break
   time.sleep(1)
  with np.load(path) as a:
   x[i].copy_(torch.from_numpy(a['z']));ys.append(a['y']);people.append(str(a['body']))
 assert not set(people[:144])&set(people[160:])
 y=torch.tensor(np.stack(ys),device='cuda',dtype=torch.float32)
 assert y.isfinite().all() and (y>=0).all() and (y<=1).all()
 return x,y
def fit(seed,x,y):
 torch.manual_seed(seed)
 m=Unified(seed).cuda()
 opt=torch.optim.AdamW([dict(params=[v for n,v in m.named_parameters() if n.split('.')[0] in ['q','space','read','norm','proj']],lr=.000065),dict(params=m.blocks.parameters(),lr=.00013),dict(params=[m.pos,m.w,m.b,*m.normout.parameters()],lr=.00055)],weight_decay=.02,fused=True)
 assert sum(len(a['params']) for a in opt.param_groups)==len(list(m.parameters()))
 best=1e6;log=[];weights=y.new_tensor([1,1.8,.35])
 for step in range(1,321):
  ids=torch.randint(144,(6,))
  m.train();opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[ids].cuda())
  err=p-y[ids]
  loss=(weights*err.square()).mean()+.35*(weights*(err[:,8:]-err[:,:-8]).square()).mean()+.12*p.diff(dim=1).square().mean()
  loss.backward()
  if step==1:
   print('gradient norms',*[round(float(v.grad.norm()),6) for v in [m.q,m.proj.weight,m.read.in_proj_weight,m.blocks[-1].linear2.weight]],flush=True)
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%40==0:
   mae=abs(predict(m,x[144:160])-y[144:160]).mean((0,1))
   metric=float((mae*weights).mean())
   log.append([step,float(loss.detach()),mae.tolist()])
   print(seed,step,mae.cpu().numpy().round(4),flush=True)
   if metric<best:state=copy.deepcopy(m.state_dict());epoch=step;best=metric
 m.load_state_dict(state)
 torch.save(state,dest/f'net{seed}.pt')
 (dest/f'train{seed}.json').write_text(json.dumps(dict(best=epoch,log=log)))
 return predict(m,x[160:]).cpu().numpy()
@torch.no_grad()
def baseline(x):
 q=model(11).eval().cuda()
 heads=[]
 for seed in [11,23,37]:
  h=Head();h.load_state_dict(torch.load(dest.parent/'context8'/f'global4_{seed}.pt',map_location='cpu',weights_only=True));heads.append(h.eval().cuda())
 rows=[]
 for batch in x.split(6):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   f=q.proj(q.norm(batch.cuda().flatten(0,1)))+q.space
   u=q.read(q.q.expand(len(f),-1,-1),f,f,need_weights=False)[0]
  p=torch.stack([h(u.float().reshape(-1,30,4,128)) for h in heads]).mean(0)
  rows.append(F.interpolate(p.transpose(1,2),size=240,mode='linear',align_corners=False).transpose(1,2)[:,:,:3])
 return torch.cat(rows).cpu().numpy()
if __name__=='__main__':
 torch.set_num_threads(4)
 x,y=dataset()
 old=baseline(x[160:])
 p=np.mean([fit(s,x,y) for s in [11,23,37]],0)
 y=y[160:].cpu().numpy()
 np.savez(dest/'test.npz',old=old,new=p,y=y)
 for pred in [old,p]:
  e=abs(pred-y)
  print('all',e.mean((0,1)),'squat',[(k,round(float(e[np.arange(32)%8==j,:,1].mean()),3)) for j,k in enumerate(tasks)],flush=True)
