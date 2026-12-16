from high import *
from torch.utils.checkpoint import checkpoint
def prefix(core,x):
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
  z=core.patch_embed(x)+core.video_mod_embed
  for blk in core.blocks[:8]:
   z=blk(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
  return z
def tail(core,z):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for blk in core.blocks[8:]:
   z=blk(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
  return core.norms_block[-1](z).reshape(-1,2,12,2,7,2,768).mean((1,3,5))
def high_features(core,z):
 if torch.is_grad_enabled():
  return torch.cat([checkpoint(tail,core,a,use_reentrant=False) for a in z.split(4)]).view(1,60,84,768)
 return tail(core,z).view(1,60,84,768)
def capture(core,cs):
 cache=[None]*len(cs)
 @torch.no_grad()
 def store(i,x):
  a=prepare(x)
  z=prefix(core,a)
  if i==0:
   d=(tail(core,z)-dense(core,a)).abs().max().item();print('split diff',d,flush=True)
   assert d<.01 and z.shape==(12,3360,768)
  cache[i]=z.cpu()
 print(render(cs,store),flush=True)
 return cache
def train():
 cs=plan()
 tr=cs['train'];dev=load('dev')
 labels=torch.tensor(np.stack([truth(c) for c in tr]),device='cuda')
 teacher_z=teacher_tokens(tr)
 torch.cuda.empty_cache()
 core,v,h=init()
 core.eval();v.train();h.train()
 assert len(core.blocks)==12 and not any(p.requires_grad for p in core.blocks[:8].parameters())
 groups=[[p for p in core.parameters() if p.requires_grad],list(v.parameters()),list(h.parameters())]
 params=sum(groups,[])
 print('parameters',*[sum(p.numel() for p in g) for g in groups],flush=True)
 opt=torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,[1e-5,8e-5,1.8e-5])],fused=True,weight_decay=.025)
 cache=capture(core,cs['dev'])
 @torch.no_grad()
 def evaluate():
  v.eval();h.eval()
  pred=torch.cat([v(high_features(core,z.cuda())) for z in cache])
  d=score(h,(pred.flatten(0,1),*dev[1:]))
  v.train();h.train()
  return d
 def save(step,d):
  state={k:p.detach().cpu() for k,p in core.named_parameters() if p.requires_grad}
  torch.save(dict(tail=state,adapter=v.state_dict(),decoder=h.state_dict(),step=step,dev=d),R/'tmp.pt')
  (R/'tmp.pt').replace(R/'best.pt')
 d=evaluate();best=float('inf');print('initial',d,flush=True)
 log=[dict(step=0,dev=d)]
 order=np.random.default_rng(366).permutation(len(tr))
 losses=[];start=time.time();tot=len(tr)//4
 opt.zero_grad(set_to_none=True)
 def store(i,x):
  nonlocal best
  j=order[i];step=i//4+1
  z=prefix(core,prepare(x))
  b=high_features(core,z)
  t=v(b);p,r=h(t)
  a=labels[j:j+1]
  geom=objective(p,r,a[:,:,:3],a[:,:,3:].unflatten(-1,(3,3)))
  sim=t[0]@teacher_z[j].T
  cos=sim.diagonal().mean()
  loss=1-cos+.08*F.cross_entropy(sim/.08,torch.arange(60,device='cuda'))+.65*geom
  (loss/4).backward()
  losses.append([loss.detach(),cos.detach(),geom.detach()])
  if i==0:
   grads=[float(b.attn.qkv.weight.grad.norm()) for b in core.blocks[8:]]
   print('grad',grads,'peak',torch.cuda.max_memory_allocated()/1e9,flush=True)
   assert all(v>0 for v in grads) and not any(p.grad is not None for p in core.blocks[:8].parameters())
  if i%4==3:
   f=min(step/35,1)*(.15+.85*math.cos(math.pi*step/tot/2)**2)
   for g,lr in zip(opt.param_groups,[.000009,.00007,.000018]):g['lr']=lr*f
   torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
   opt.step();opt.zero_grad(set_to_none=True)
   if step%10==0 or step in [1,tot]:
    avg=torch.stack([torch.stack(l) for l in losses]).mean(0).tolist();losses.clear()
    row=dict(step=step,train=avg,seconds=time.time()-start)
    if step in [10,40,100,180,260,340,400,tot]:
     d=evaluate();row['dev']=d
     if quality(d)<best:best=quality(d);save(step,d)
    print(row,flush=True);log.append(row)
    (R/'training.json').write_text(json.dumps(log,indent=2))
 print(render([tr[j] for j in order],store),flush=True)
 print('finished',tot,flush=True)
if __name__=='__main__':train()
