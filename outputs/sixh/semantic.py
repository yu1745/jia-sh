from common import *
from model import NewModel
import copy
names='heading turn bend bend_phase lean left_arm right_arm left_sweep right_sweep x y z'.split()
sizes=[8,3,4,3,3,3,3,3,3,3,3,3]
def delta(v):
 return torch.cat([v[:,1:],v[:,-1:]],1)-torch.cat([v[:,:1],v[:,:-1]],1)
def actions(j,c):
 z=j.unflatten(1,(25,4)).mean(2)
 hip=z[:,:,11:13].mean(2);up=z[:,:,5:7].mean(2)-hip
 s=.4*F.normalize(z[:,:,11]-z[:,:,12],dim=-1)+.6*F.normalize(z[:,:,5]-z[:,:,6],dim=-1)
 yaw=torch.atan2(s[...,2],s[...,0])
 sin,cos=yaw.sin(),yaw.cos()
 bend=torch.rad2deg(torch.atan2(up[...,0]*sin-up[...,2]*cos,up[...,1]))
 lean=torch.rad2deg(torch.atan2(up[...,0]*cos+up[...,2]*sin,up[...,1]))
 def bins(v,*ts):return sum((v>t).long() for t in ts)
 d=delta(yaw)
 labels=[torch.floor(yaw*(4/math.pi)+.5).long()%8,bins(torch.rad2deg(torch.atan2(d.sin(),d.cos())),-12,12),bins(bend,-12,12,35),bins(delta(bend),-7,7),bins(lean,-10,10)]
 for i in [5,6]:labels.append(bins(z[:,:,i+4,1]-z[:,:,i,1],-.24,.04))
 for i in [5,6]:labels.append(bins(delta(z[:,:,i+4,0]-z[:,:,i,0]),-.13,.13))
 v=delta(c.unflatten(1,(25,4)).mean(2)+hip)
 for i,t in enumerate([.045,.035,.055]):labels.append(bins(v[...,i],-t,t))
 return torch.stack(labels,-1)
def make():
 m=NewModel('perspective')
 m.load_state_dict(torch.load(H/'best.pt',map_location='cpu',weights_only=True)['state'])
 for k in ['head','detail','smooth','residual','camera_proj','camera_net','camera_out','correction']:delattr(m,k)
 m.semantic=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,384),nn.GELU(),nn.Linear(384,sum(sizes)))
 return m.cuda().to(memory_format=torch.channels_last)
def predict(logits):return torch.stack([x.argmax(-1) for x in logits.split(sizes,-1)],-1)
def train(steps=1600):
 torch.manual_seed(3182);torch.set_num_threads(3)
 m=make();ema=copy.deepcopy(m).requires_grad_(False).eval()
 live=[p for p in m.state_dict().values() if p.is_floating_point()]
 avg=[p for p in ema.state_dict().values() if p.is_floating_point()]
 opt=torch.optim.AdamW([dict(params=[p for n,p in m.named_parameters() if not n.startswith('semantic.')],lr=torch.tensor(.00001,device='cuda')),dict(params=m.semantic.parameters(),lr=torch.tensor(.0001,device='cuda'))],weight_decay=.025,capturable=True,fused=True)
 reader=Reader();plan=dict(old=-40,train=-70,extra=-70,travel=-80,diverse=-80)
 buf=torch.empty((8,*SHAPE),device='cuda',dtype=torch.uint8)
 j=torch.empty(8,100,17,3,device='cuda');c=torch.empty(8,100,3,device='cuda')
 idx=torch.tensor(swap,device='cuda');sign=torch.tensor([-1.,1.,1.],device='cuda')
 stat=torch.zeros(1,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  r=torch.rand(6,8,1,1,1,1,device='cuda')
  flip=r[0]<.5
  x=torch.where(flip,buf.flip(3),buf).float()/127.5-1
  gain=(r[1:4].flatten(1).T.contiguous().repeat(1,4).reshape(8,1,1,1,12)-.5)*.32
  x=((x+1)*(1+gain+(r[4]-.5)*.4)-1+(r[5]-.5)*.25).clamp(-1,1)
  y=actions(torch.where(flip.squeeze(-1),j.index_select(2,idx)*sign,j),torch.where(flip.reshape(8,1,1),c*sign,c))
  logits=m(x)
  ls=[F.cross_entropy(l.flatten(0,1),a.flatten()) for l,a in zip(logits.split(sizes,-1),y.unbind(-1))]
  loss=(sum(ls)+ls[0]+ls[1]+ls[2])/15
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
  opt.step();stat.add_(loss.detach())
 start=time.time()
 for i,(x,(jj,cc,_)) in reader.iterate(plan,0,steps,3182):
  buf.copy_(x,non_blocking=True);reader.done[i%3].record()
  j.copy_(jj);c.copy_(cc)
  f=min((i+1)/100,1)*(.15+.85*math.cos(math.pi*i/steps/2)**2)
  for group,lr in zip(opt.param_groups,[.000018,.001]):group['lr'].fill_(lr*f)
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  t=i+1
  if t%10==0:
   with torch.no_grad():torch._foreach_lerp_(avg,live,max(10/t,.08))
  if t%100==0:
   print(t,stat.item()/100,round(time.time()-start,1),flush=True);assert torch.isfinite(stat).all();stat.zero_()
  if t in [400,steps]:atomic(H/f'sem{t}.pt',dict(state=ema.state_dict(),names=names,sizes=sizes,step=t))
 reader.pool.shutdown()
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):train()
