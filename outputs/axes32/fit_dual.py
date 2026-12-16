from dual import *
def fit(v,m,x,y,cs,val,dev,steps=1800):
 torch.manual_seed(366)
 # Match the control RNG sequence.
 _=head('joint/mix');del _
 t=teacher()
 j=targets([dict(c,start=c['start']+68) for c in cs]).cuda()
 flip_idx=torch.tensor(swap,device='cuda')
 sign=torch.tensor([-1.,1.,1.],device='cuda')
 with torch.no_grad():
  teach=torch.stack([torch.cat([t(a) for a in b.split(32)]) for b in (j,j.index_select(2,flip_idx)*sign)])
 del j,t
 v.train();m.train()
 ema=copy.deepcopy(v).requires_grad_(False).eval();avg=copy.deepcopy(m).requires_grad_(False).eval()
 def values(a,b):return [p for model in (a,b) for p in model.state_dict().values() if p.is_floating_point()]
 live=values(v,m);shadow=values(ema,avg)
 params=[p for p in list(m.parameters())+list(v.parameters()) if p.requires_grad]
 groups=[[p for k,p in v.named_parameters() if not k.startswith('encoder.')],list(v.encoder.parameters()),list(m.parameters())]
 rates=[.00011,.000044,.000024]
 if '--fast-free' in sys.argv:
  fresh=[*v.free.parameters(),*m.proj.free.parameters()]
  ids={id(p) for p in fresh}
  groups=[[p for p in g if id(p) not in ids] for g in groups]+[fresh]
  rates.append(.001)
  assert len({id(p) for g in groups for p in g})==len(params)
 opt=torch.optim.AdamW([dict(params=g,lr=torch.tensor(.00001,device='cuda')) for g in groups],capturable=True,fused=True,weight_decay=.025)
 buf=torch.empty_like(x[:4],device='cuda')
 idx=torch.empty(4,device='cuda',dtype=torch.long)
 stats=torch.zeros(3,device='cuda')
 labels=torch.arange(240,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  r=torch.rand(6,4,1,1,1,1,device='cuda')
  flip=r[0]<.5
  a=torch.where(flip,buf.flip(3),buf).float()/127.5-1
  gain=(r[1:4].flatten(1).T.contiguous().repeat(1,4).reshape(4,1,1,1,12)-.5)*.4
  a=((a+1)*(1+gain+(r[4]-.5)*.3)-1+(r[5]-.5)*.2).clamp(-1,1)
  b=y[idx];mask=flip.view(4)
  signs=torch.where(mask[:,None],sign,1.).view(4,1,3)
  p=b[:,:,:3]*signs
  rot=b[:,:,3:].unflatten(-1,(3,3))*signs[:,:,:,None]*signs[:,:,None,:]
  target=teach[mask.long(),idx]
  z=v(a)
  q,h=m(z)
  geom=objective(q,h,p,rot)
  sim=z[...,:32].flatten(0,1)@target.flatten(0,1).T
  cos=sim.diagonal().mean()
  loss=1-cos+.08*F.cross_entropy(sim/.08,labels)+.65*geom
  loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
  stats.add_(torch.stack([loss.detach(),cos.detach(),geom.detach()]))
 def evaluate():
  pred=embed(ema,val)
  d=score(avg,(pred.flatten(0,1),*dev[1:]))
  avg.eval()
  return d
 d=evaluate();best=quality(d);save_dual(0,d,avg,ema);print('pre',d,flush=True)
 rng=np.random.default_rng(366)
 order=np.concatenate([rng.permutation(len(cs)) for _ in range(steps*4//len(cs)+1)])[:steps*4].reshape(steps,4)
 slots=[torch.empty_like(buf,device='cpu',pin_memory=True) for _ in range(3)]
 events=[torch.cuda.Event() for s in slots]
 log=[];start=time.time()
 for i,ix in enumerate(order):
  k=i%3;events[k].synchronize()
  torch.index_select(x,0,torch.from_numpy(ix),out=slots[k])
  buf.copy_(slots[k],non_blocking=True);events[k].record();idx.copy_(torch.from_numpy(ix))
  f=min((i+1)/100,1)*(.12+.88*math.cos(math.pi*i/steps/2)**2)
  for group,lr in zip(opt.param_groups,rates):group['lr'].fill_(lr*f)
  if i<12:
   step()
   if i==10:print('grad',v.encoder[0].weight.grad.norm().item(),m.proj.token.weight.grad.norm().item(),m.proj.free.weight.grad.norm().item(),v.free[1].weight.grad.norm().item(),flush=True)
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  s=i+1
  if s%10==0:
   with torch.no_grad():torch._foreach_lerp_(shadow,live,max(10/s,.11))
  if s%100==0:
   d=evaluate();row=dict(step=s,seconds=time.time()-start,train=(stats/100).tolist(),dev=d)
   assert stats.isfinite().all() and np.isfinite(quality(d))
   stats.zero_();log.append(row);print('dual',row,flush=True)
   if quality(d)<best:best=quality(d);save_dual(s,d,avg,ema)
   (OUT/'training.json').write_text(json.dumps(log,indent=2))
