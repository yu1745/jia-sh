from follow_cache import *
import copy
types=['base','depth','turn','both']
def initial(name):
 return head('joint/e2e').eval() if name=='resnet' else restore_head(name)[0].decoder.eval()
def aux(q,a,p,r,mode):
 loss=objective(q,a,p,r)
 if mode in ('depth','both'):
  # Graded speed, sign margin and near-stillness, over half and one second.
  for dt,scale in [(15,.08),(30,.14)]:
   u=p[:,dt:,2]-p[:,:-dt,2];v=q[:,dt:,2]-q[:,:-dt,2]
   active=(u.abs()>=scale).float()
   silent=(u.abs()<=.02).float()
   loss=loss+.11*((1+active)*F.smooth_l1_loss(v,u,beta=.035,reduction='none')/scale+.6*active*F.relu(1.1-u.sign()*v/scale)+.45*silent*(v/scale).abs()).mean()
 if mode in ('turn','both'):
  f=ortho(a)[...,::2,2];g=r[...,::2,2]
  ok=g.square().sum(-1)>.0625
  f=F.normalize(f,dim=-1,eps=.01);g=F.normalize(g,dim=-1,eps=.01)
  weight=1+(g[...,1]<0).float()+.7*(torch.arange(240,device='cuda')<30).float()
  loss=loss+.38*((1-(f*g).sum(-1))*weight*ok).mean()
  def arc(x):
   u=x[:,:-12];v=x[:,12:]
   return torch.stack([(u*v).sum(-1),u[...,0]*v[...,1]-u[...,1]*v[...,0]],-1)
  t=arc(g)
  loss=loss+.20*((arc(f)-t).abs().mean(-1)*(ok[:,12:]&ok[:,:-12])*(1+2*(t[...,0]<.6).float())).mean()
 return loss
@torch.no_grad()
def pred(m,x):
 return torch.cat([torch.cat([p,ortho(a).flatten(2)],2) for p,a in (m(z) for z in x.split(16))])
def fit(name,mode,x,y,steps=600):
 m=initial(name).train();ema=copy.deepcopy(m).requires_grad_(False).eval()
 torch.manual_seed(772)
 lr=torch.tensor(.000003,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.02)
 rng=np.random.default_rng(42);order=np.concatenate([rng.permutation(N) for i in range(6)])[:steps*16].reshape(steps,16)
 ids=torch.zeros(16,dtype=torch.long,device='cuda')
 stat=torch.zeros(1,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  q,a=m(x[ids]);target=y[ids]
  loss=aux(q,a,target[:,:,:3],target[:,:,3:].unflatten(-1,(3,3)),mode)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  stat.add_(loss.detach())
 vals=list(ema.parameters());live=[v.detach() for v in m.parameters()]
 curve=[];t=time.time()
 for i,ix in enumerate(order):
  ids.copy_(torch.from_numpy(ix))
  lr.fill_(.000032*min((i+1)/50,1)*(.1+.9*math.cos(math.pi*i/steps/2)**2))
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  if (i+1)%5==0:torch._foreach_lerp_(vals,live,max(5/(i+1),.12))
  if (i+1)%100==0:
   d=pred(ema,x[N:N+42]);gt=y[N:N+42]
   err=angle(d[:,:,3:].unflatten(-1,(3,3)),gt[:,:,3:].unflatten(-1,(3,3)))
   curve.append(dict(step=i+1,loss=stat.item()/100,rot=err.mean().item(),mm=1000*(gt[:,:,2]-d[:,:,2]).abs().mean().item()))
   stat.zero_()
   assert np.isfinite(list(curve[-1].values())).all()
 print(name,mode,curve[-1],time.time()-t,flush=True)
 torch.save(ema.state_dict(),E/f'{name}_{mode}.pt')
 (E/f'{name}_{mode}.json').write_text(json.dumps(curve,indent=2))
 return ema
def run():
 y=torch.from_numpy(np.load(T/'targets.npy')).cuda()
 for name in ['resnet','k6_space']:
  x=torch.from_numpy(np.load(T/(name+'.npy'))).float().cuda()
  assert len(y)==len(x)==2001
  out={'old':pred(initial(name),x[-195:]).cpu().numpy()}
  for mode in types:
   if (E/f'{name}_{mode}.pt').exists():
    m=initial(name);m.load_state_dict(torch.load(E/f'{name}_{mode}.pt',map_location='cpu',weights_only=True))
   else:m=fit(name,mode,x,y)
   out[mode]=pred(m,x[-195:]).cpu().numpy()
   np.savez(E/f'{name}_test.npz',**out)
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):run()

