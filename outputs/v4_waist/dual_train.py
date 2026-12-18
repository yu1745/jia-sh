from dual_cache import *
from torch.utils.checkpoint import checkpoint
idx=torch.arange(120).reshape(-1,10,6).transpose(1,2).reshape(-1).argsort().cuda()
def feat(e,i,n=0):
 z=torch.load(store/f'{i}.pt',map_location='cpu',weights_only=True).cuda()
 def part(x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for b in e.blocks[12-n:]:
    x=b(x,T=10,H_patches=24,W_patches=14,mode='video')[0]
   return e.norms_block[-1](x).reshape(-1,12,2,7,2,768).mean((2,4))
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  for b in e.blocks[8:12-n]:
   z=b(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
 if n and torch.is_grad_enabled():
  a=torch.cat([checkpoint(part,w,use_reentrant=False) for w in z.split(3)])
 else:a=part(z)
 return a.index_select(0,idx).reshape(1,60,2,84,768).mean(2).half()
def new():
 m=Model()
 m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt',map_location='cpu',weights_only=True))
 return m.cuda()
def load(e,i,n):
 if n:return feat(e,i,n)
 path=store/f'last{i}.pt'
 if not path.exists():
  with torch.no_grad():torch.save(feat(e,i).cpu(),path)
 return torch.load(path,weights_only=True).cuda()
def train(tag,n):
 e=reproduce.core().requires_grad_(False)
 m=new().train()
 if n:e.blocks[12-n:].requires_grad_(True)
 pp=[v for v in e.parameters() if v.requires_grad]
 opt=torch.optim.AdamW([dict(params=m.parameters(),lr=4e-5),dict(params=pp,lr=2e-6)],weight_decay=.025,fused=True)
 y=labels(data);torch.manual_seed(234)
 loss=[];t=time.time()
 for j,i in enumerate(tr):
  opt.zero_grad(set_to_none=True)
  synth=tag=='synth' and j%4==3
  k='s'+str(j//4) if synth else i
  x=load(e,k,n)
  g=torch.from_numpy(np.load(store/f'y{k[1:]}.npy') if synth else y[i]).cuda()[None]
  mask=(torch.rand(1,30,device='cuda')<.12).repeat_interleave(2,dim=1)
  l=objective(m,x,g,mask)@x.new_tensor([2.,.35,1.3,.24,.055],dtype=torch.float32)
  l.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  if n:torch.nn.utils.clip_grad_norm_(pp,1.,error_if_nonfinite=True)
  opt.step();loss.append(l.item())
  if j%16==15:print(tag,j+1,np.mean(loss[-16:]),time.time()-t,torch.cuda.max_memory_allocated()//2**20,flush=True)
 torch.save(dict(model=m.state_dict(),tail={k:p.detach().cpu() for k,p in e.named_parameters() if p.requires_grad},loss=loss),dest/f'{tag}.pt')
if __name__=='__main__':
 for tag,n in [('control',0),('vit2',2),('vit4',4),('synth',0)]:
  if not (dest/f'{tag}.pt').exists():train(tag,n)
