from common import *
import argparse,copy
def fit(cfg):
 torch.set_num_threads(3);torch.manual_seed(cfg.seed)
 teacher=teacher_init();dev=dataset('dev',3)
 name=cfg.name; arch=cfg.arch
 plan=dict(old=cfg.old,train=cfg.train,extra=cfg.extra,travel=cfg.travel,diverse=cfg.diverse)
 if cfg.tail:plan={k:-n for k,n in plan.items()}
 source=H.parent/'scale10k/m26.pt' if cfg.init=='old' else H/(cfg.init+'.pt')
 if arch=='base':m=restore(source)
 else:
  from model import NewModel
  m=NewModel(arch)
  weights=torch.load(source,map_location='cpu',weights_only=True)['state']
  missing,unexpected=m.load_state_dict(weights,strict=False)
  print('new params',missing,'skipped',unexpected)
  m.cuda();m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
 if arch=='rgb18' and cfg.pretrained:
  from safetensors.torch import load_file
  from torchvision.models import resnet18
  net=resnet18(weights=None)
  net.load_state_dict(load_file(str(P/'r18.safetensors')))
  m.encoder.load_state_dict(nn.Sequential(*list(net.children())[:7]).state_dict())
  del net
 ema=copy.deepcopy(m).requires_grad_(False).eval()
 avg=[x for x in ema.state_dict().values() if x.is_floating_point()]
 live=[x for x in m.state_dict().values() if x.is_floating_point()]
 steps=cfg.steps;seed=cfg.seed
 groups=m.parameters()
 if arch=='rgb18':
  groups=[dict(params=[p for k,p in m.named_parameters() if not k.startswith(('encoder.','adapter.'))]),dict(params=m.encoder.parameters(),lr=torch.tensor(.00001,device='cuda')),dict(params=m.adapter.parameters(),lr=torch.tensor(.00001,device='cuda'))]
 opt=torch.optim.AdamW(groups,lr=torch.tensor(.00001,device='cuda'),fused=True,capturable=True,weight_decay=.025)
 lr=opt.param_groups[0]['lr']
 reader=Reader()
 reader.view=arch in ('perspective','rgb18')
 aux=torch.empty((8,100,3),device='cuda')
 buf=torch.empty((8,*SHAPE),device='cuda',dtype=torch.uint8)
 j,c,u=[torch.empty((8,*shape),device='cuda') for shape in [(100,17,3),(100,3),(25,17,2)]]
 aug=torch.rand(steps,16 if cfg.color else 8,8,1,1,1,1,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+7))
 warm=min(350,steps//10)
 rates=torch.tensor([cfg.lr*min((i+1)/warm,1)*(.08+.92*.5*(1+math.cos(math.pi*max(0,i-warm)/(steps-warm)))) for i in range(steps)],device='cuda')
 jitter=torch.empty_like(aug[0])
 swapidx=torch.tensor(swap,device='cuda')
 sign=torch.tensor([-1.,1.,1.],device='cuda');plane=sign[:2];offset=torch.tensor([1.,0.],device='cuda')
 stats=torch.zeros(2,device='cuda')
 def stage(i,batch):
  x,target=batch
  buf.copy_(x,non_blocking=True);reader.done[i%3].record()
  for out,a in zip((j,c,u,aux),target):out.copy_(a,non_blocking=True)
  if arch=='rgb18':
   opt.param_groups[1]['lr'].copy_(rates[i]*cfg.enc_mult)
   opt.param_groups[2]['lr'].copy_(rates[i]*8)
  lr.copy_(rates[i]);jitter.copy_(aug[i])
 def step():
  flip=jitter[2]<cfg.flip
  inp=torch.where(flip,buf.flip(3),buf).float()/127.5-1
  inp=inp*(.8+.4*jitter[0])+.2*jitter[1]-.1
  if cfg.color:
   def rgb(v):return (v.flatten(1).T.contiguous().repeat(1,4).reshape(8,1,1,1,12)-.5)
   active=(jitter[7]<cfg.prob).float()
   gain=(rgb(jitter[3:6])*.38+(jitter[8]-.5)*.35)*active
   bias=(rgb(jitter[9:12])*.10+(jitter[12]-.5)*.20)*active
   gamma=(jitter[13]-.5)*.53*active
   inp=inp.clamp(-1.,1.)
   inp=inp+(1-inp.square())*gamma
   inp=(inp*(1+gain)+gain+bias).clamp_(-1.,1.)
   if cfg.color>=2:
    rgbview=inp.view(8,25,192,112,4,3)
    gray=rgbview.mean(-1,True)
    sat=(jitter[14]-.65)*.85*active
    inp=(rgbview+(rgbview-gray)*sat.unsqueeze(-1)).flatten(-2)
   if cfg.soft:
    smooth=F.avg_pool2d(inp.flatten(0,1).permute(0,3,1,2),3,1,1,count_include_pad=False)
    smooth=smooth.permute(0,2,3,1).reshape_as(inp)
    inp=torch.lerp(inp,smooth,(jitter[15]-.64).clamp_min(0)*2.1)
  jj=torch.where(flip.squeeze(-1),j.index_select(2,swapidx)*sign,j)
  cc=torch.where(flip.reshape(8,1,1),c*sign,c)
  uu=torch.where(flip.squeeze(-1),u.index_select(2,swapidx)*plane+offset,u)
  if cfg.reverse:
   rev=jitter[6]<cfg.reverse
   backward=inp.reshape(8,25,192,112,4,3).flip((1,4)).reshape_as(inp)
   inp=torch.where(rev,backward,inp)
   jj=torch.where(rev.squeeze(-1),jj.flip(1),jj)
   cc=torch.where(rev.reshape(8,1,1),cc.flip(1)-cc[:,-1:],cc)
   uu=torch.where(rev.squeeze(-1),uu.flip(1),uu)
  a,b,hm=m(inp)
  loss,pose,tr,z=lossvec(a,b,hm,jj,cc,uu,teacher)
  objective=loss
  if cfg.consistency:
   # EMA teacher sees the opposite horizontal flip with the original colors.
   with torch.no_grad():
    other=torch.where(flip,buf,buf.flip(3))
    if cfg.reverse:
     other=torch.where(rev,other.reshape(8,25,192,112,4,3).flip((1,4)).reshape_as(other),other)
    ta,tb,th=ema(other.float()/127.5-1)
    tj,tc=unpack(ta,tb,teacher)
    tj=tj.index_select(2,swapidx)*sign
    tc=tc*sign
    th=th.index_select(1,swapidx).reshape(-1,17,24,14).flip(3).flatten(2)
   objective=objective+cfg.consistency*(2.5*(pose-tj).abs().mean()+1.3*(tr-tc).abs().mean()+.035*F.kl_div(hm.log_softmax(-1),th.softmax(-1),reduction='none').sum(-1).mean())
  if reader.view:
   ground=torch.where(rev.reshape(8,1,1),aux.flip(1),aux) if cfg.reverse else aux
   err=m.view_prediction-ground
   span=err[:,:,0]
   objective=objective+cfg.project*(span.abs().mean()+2*(span-span.mean(1,True)).abs().mean()+.12*err[:,:,1:].abs().mean())
  if cfg.depth:
   dz=tr[:,:,2]-cc[:,:,2]
   objective=objective+cfg.depth*(dz.abs().mean()+.5*(dz-dz.mean(1,True)).abs().mean()+.35*dz.diff(dim=1).abs().mean())
  if cfg.local:
   objective=objective+cfg.local*((pose-jj).norm(dim=-1).mean()+(pose-jj).diff(dim=1).norm(dim=-1).mean())
  opt.zero_grad(set_to_none=True);objective.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
  opt.step()
  stats.add_(torch.stack([loss.detach(),objective.detach()]))
 def save(model,step,metrics):
  atomic(H/(name+'.pt'),dict(state=model.state_dict(),arch=arch,step=step,metrics=metrics,config=vars(cfg)))
 print(name,plan,sum(v.numel() for v in m.parameters()),flush=True)
 begin=time.perf_counter()
 for i,batch in reader.iterate(plan,0,12,seed):stage(i,batch);step()
 if arch=='rgb18':
  print('first conv grad',m.encoder[0].weight.grad.norm().item(),flush=True)
  assert m.encoder[0].weight.grad.norm().item()>0
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
 log=[];best=float('inf');stats.zero_();last=12
 for i,batch in reader.iterate(plan,12,steps,seed):
  stage(i,batch);g.replay()
  t=i+1
  if t%10==0:
   with torch.no_grad():torch._foreach_lerp_(avg,live,max(10/t,cfg.ema))
  if t%100==0 or t==steps:
   losses=(stats/(t-last)).tolist();last=t;stats.zero_()
   if not math.isfinite(losses[0]):raise RuntimeError('nonfinite loss')
   row=dict(name=name,step=t,total=steps,train_loss=losses[0],objective=losses[1],lr=lr.item(),seconds=round(time.perf_counter()-begin,2))
   print(name,t,round(losses[0],5),row['seconds'],flush=True)
   atomic(H/(name+'_status.json' if arch=='rgb18' else 'status.json'),row)
   if t%cfg.every==0 or t==steps or t==500:
    metrics,s,ids=evaluate(ema,dev,teacher)
    ema.eval()
    score=metrics['joint_mm']+metrics['xyz_mm']+.5*metrics['depth_mm']
    row.update(metrics,score=score)
    if score<best:
     best=score;save(ema,t,metrics)
     np.savez(P/(name+'.npz'),metrics=s,ids=ids)
    print('dev',t,round(metrics['loss'],5),round(metrics['joint_mm'],3),round(metrics['depth_mm'],3),round(score,3),flush=True)
   log.append(row)
   with (H/(name+'.csv')).open('a',newline='') as f:
    w=csv.DictWriter(f,fieldnames='name step total train_loss objective lr seconds'.split()+cols.split()+['loss','score'])
    if len(log)==1:w.writeheader()
    w.writerow(row)
 if cfg.color:
  save_path=H/(name+'_end.pt')
  atomic(save_path,dict(state=ema.state_dict(),arch=arch,step=steps,metrics=metrics,config=vars(cfg)))
 reader.pool.shutdown()
 print('complete',name,best,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('name')
 for k,v in dict(pretrained=1,enc_mult=3.,arch='base',init='old',train=0,extra=0,travel=0,diverse=0,tail=0,old=100,steps=8000,seed=663,lr=.00009,depth=0.,local=0.,ema=.04,flip=.5,reverse=0.,color=0,soft=0,consistency=0.,project=.38,prob=.7,every=1000).items():p.add_argument('--'+k,type=type(v),default=v)
 cfg=p.parse_args()
 with torch.cuda.stream(torch.cuda.Stream()):fit(cfg)




