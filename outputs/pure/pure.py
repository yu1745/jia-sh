from pathlib import Path
import sys,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'distill'))
from distill import *
from pure_net import Pure,create,packed,Q
def load_long():
 cs=[c for c in json.loads((ROOT/'plan.json').read_text()) if (Q/f"{c['index']}.npy").exists()]
 assert all(c['id'] not in banned and c['actual'] not in ('02','04') for c in cs)
 dev=cs[::20];hold={r['id'] for r in dev};train=[r for r in cs if r['id'] not in hold]
 def read(cs):
  x=np.empty((len(cs),60,192,112,12),dtype='uint8')
  for i,c in enumerate(cs):x[i]=packed(np.load(Q/f"{c['index']}.npy"))
  return torch.from_numpy(x),targets([dict(c,start=c['start']+68) for c in cs]),cs
 print('long train,monitor',len(train),len(dev),flush=True)
 return read(train),read(dev)
@torch.no_grad()
def check(m,t,data):
 m.eval();x,y,_=data
 p=torch.cat([encode(m,a.cuda()) for a in x.split(4)])
 q=t(y.cuda());q=q if p.shape[1]==60 else q[:,17:42]
 sim=p@q.transpose(1,2)
 return [(p*q).sum(-1).mean().item(),(sim.argmax(2)==torch.arange(q.size(1),device='cuda')).float().mean().item()]
def fit(long=False,steps=1600):
 torch.manual_seed(6421);tag='long' if long else 'warm'
 t=teacher();m=create('warm' if long else None)
 ema=copy.deepcopy(m).requires_grad_(False).eval()
 live=[p for p in m.state_dict().values() if p.is_floating_point()]
 avg=[p for p in ema.state_dict().values() if p.is_floating_point()]
 opt=torch.optim.AdamW([dict(params=[p for k,p in m.named_parameters() if not k.startswith('encoder.')],lr=torch.tensor(.0001,device='cuda')),dict(params=m.encoder.parameters(),lr=torch.tensor(.00001,device='cuda'))],weight_decay=.025,capturable=True,fused=True)
 b,n=(4,60) if long else (8,25)
 buf=torch.empty((b,n,192,112,12),device='cuda',dtype=torch.uint8)
 j=torch.empty(b,240,17,3,device='cuda')
 if long:
  (videos,ys,cs),dev=load_long()
  rng=np.random.default_rng(42)
  order=np.concatenate([rng.permutation(len(cs)) for _ in range(steps*b//len(cs)+1)])[:steps*b].reshape(steps,b)
  def batches():
   slots=[torch.empty_like(buf,device='cpu',pin_memory=True) for _ in range(3)]
   events=[torch.cuda.Event() for _ in slots]
   for i,ix in enumerate(order):
    k=i%3;events[k].synchronize()
    torch.index_select(videos,0,torch.from_numpy(ix),out=slots[k])
    yield i,(slots[k],(ys[ix],))
    events[k].record()
  it=batches()
 else:
  dev=dataset_rgb('dev',3)
  reader=RGB();it=reader.iterate(dict(old=-40,train=-70,extra=-70,travel=-80,diverse=-80),0,steps,2190)
 idx=torch.tensor(swap,device='cuda');sign=torch.tensor([-1.,1.,1.],device='cuda')
 labels=torch.arange(b*n,device='cuda');stat=torch.zeros(3,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  r=torch.rand(6,b,1,1,1,1,device='cuda')
  flip=r[0]<.5
  x=torch.where(flip,buf.flip(3),buf).float()/127.5-1
  gain=(r[1:4].flatten(1).T.contiguous().repeat(1,4).reshape(b,1,1,1,12)-.5)*.42
  x=((x+1)*(1+gain+(r[4]-.5)*.4)-1+(r[5]-.5)*.25).clamp(-1,1)
  q=t(torch.where(flip.squeeze(-1),j.index_select(2,idx)*sign,j))
  if not long:q=q[:,17:42]
  p=F.normalize(m(x),dim=-1)
  score=p.flatten(0,1)@q.flatten(0,1).T
  cos=score.diag().mean()
  loss=1-cos+.12*F.cross_entropy(score/.08,labels)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
  stat.add_(torch.stack([loss.detach(),cos.detach(),(score.argmax(1)==labels).float().mean()]))
 best=-1;log=[];start=time.time()
 print('parameters',sum(p.numel() for p in m.parameters()),'initial',check(ema,t,dev),flush=True)
 for i,(x,(y,)) in it:
  buf.copy_(x,non_blocking=True);j.copy_(y)
  if not long:reader.done[i%3].record()
  f=min((i+1)/100,1)*(.13+.87*math.cos(math.pi*i/steps/2)**2)
  for group,lr in zip(opt.param_groups,[.00028,.000105] if long else [.00055,.00015]):group['lr'].fill_(lr*f)
  if i<12:
   step()
   if i==10:print('conv grad',m.encoder[0].weight.grad.norm().item(),flush=True)
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  s=i+1
  if s%10==0:
   with torch.no_grad():torch._foreach_lerp_(avg,live,max(10/s,.1))
  if s%100==0:
   row=dict(step=s,train=(stat/100).tolist(),seconds=round(time.time()-start,1));assert stat.isfinite().all();stat.zero_()
   if s%400==0 or s in (100,steps):
    row['dev']=check(ema,t,dev)
    if row['dev'][0]>best:
     best=row['dev'][0];atomic(ROOT/(tag+'.pt'),dict(state=ema.state_dict(),step=s,metrics=row['dev']))
   print(tag,row,flush=True);log.append(row);atomic(ROOT/(tag+'.json'),log)
 if not long:reader.pool.shutdown()
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):fit('long' in sys.argv,2000 if 'long' in sys.argv else 1600)
