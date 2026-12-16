"""Orientation-only, identical frozen V-JEPA features. Train/validation only here."""
from probe_train import J,U,T,L,N,D,seeds,bs,Grid,Block,np,torch,nn,F,time,math,sys,json,copy
import hashlib
O=J/'orient'
O.mkdir(exist_ok=True)
steps=1500
def feature_rows(indices):
 return torch.from_numpy(np.stack([np.load(U/f'vj{i}.npy') for i in indices]).reshape(-1,60,84,768))
def labels():
 y=torch.from_numpy(np.load(T/'targets.npy')).float()
 return y[:,:,3:].reshape(-1,240,3,3)
def ortho(x):
 a=F.normalize(x[...,:3],dim=-1)
 c=F.normalize(torch.linalg.cross(a,x[...,3:]),dim=-1)
 return torch.stack((a,torch.linalg.cross(c,a),c),-1)
def error(a,b):
 return (((a*b).sum((-2,-1))-1)*.5).clamp(-1,1).acos().rad2deg()
def tr(w=128,heads=4):
 return nn.TransformerEncoderLayer(w,heads,3*w,.08,'gelu',batch_first=True,norm_first=True)
class ReadQueries(nn.Module):
 def __init__(self,spatial):
  super().__init__()
  self.channels=nn.Sequential(nn.Linear(768,32),nn.LayerNorm(32),nn.GELU())
  self.position=nn.Parameter(torch.randn(1,84,64)*.1)
  self.norm=nn.LayerNorm(64)
  self.kv=nn.Linear(64,128)
  self.q=nn.Parameter(torch.randn(8,256)*.3)
  self.to_query=nn.Linear(256,64)
  self.output=nn.Sequential(nn.Linear(64,256),nn.LayerNorm(256))
  self.down=nn.Linear(256,128)
  self.time=nn.Parameter(torch.randn(1,60,128)*.02)
  self.sequence=tr()
  self.merge=nn.Sequential(nn.Linear(8*128,128),nn.LayerNorm(128),nn.GELU())
  self.space=tr(64,2) if spatial else nn.Identity()
 def forward(self,x):
  b=x.size(0)
  v=self.channels(x)
  v=torch.cat([v,v.diff(dim=1,prepend=v[:,:1])],-1).reshape(b*60,84,64)
  v=self.norm(self.space(v+self.position))
  k,t=self.kv(v).view(b*60,84,2,2,32).permute(2,0,3,1,4).unbind(0)
  q=self.to_query(self.q).view(8,2,32).transpose(0,1).unsqueeze(0).expand(b*60,-1,-1,-1).contiguous()
  a=F.scaled_dot_product_attention(q,k,t).transpose(1,2).reshape(b,60,8,64)
  h=self.down(self.output(a)+self.q)
  z=self.sequence(h.transpose(1,2).reshape(8*b,60,128)+self.time)
  return self.merge(z.view(b,8,60,128).transpose(1,2).reshape(b,60,-1))
class Orient(nn.Module):
 def __init__(self,kind):
  super().__init__()
  self.kind=kind
  self.register_buffer('mean',torch.zeros(768))
  self.register_buffer('inv',torch.ones(768))
  self.time=nn.Parameter(torch.randn(1,60,128)*.02)
  self.output=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,24))
  self.ctx=nn.Sequential(tr(),tr())
  if kind in ('A','B'):
   self.spatial=nn.Sequential(Grid(768),nn.Linear(1152,128),nn.LayerNorm(128),nn.GELU())
  else:self.spatial=ReadQueries(kind=='D')
  self.temporal=nn.Sequential(*[Block(128,d) for d in (1,2,4,8)]) if kind=='A' else (nn.Sequential(tr(),tr()) if kind=='B' else nn.Identity())
 def forward(self,x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=self.spatial((x.float()-self.mean)*self.inv)
   if self.kind=='A':v=self.temporal(v.transpose(1,2)).transpose(1,2)+self.time
   else:v=self.temporal(v+self.time)
   return self.output(self.ctx(v)).float().reshape(-1,240,6)
def loss(x,r):
 # Supervise two basis vectors and the derived forward axis. No Euler-angle wrapping.
 t=r[...,:2].transpose(-1,-2).flatten(-2)
 e=x-t
 forward=torch.linalg.cross(x[...,:3],x[...,3:])-r[...,2]
 return e.abs().mean()+.45*forward.abs().mean()+.25*e.diff(dim=1).abs().mean()
def train(kind,seed,x,y,stats):
 tag=kind+str(seed)
 torch.manual_seed(seed)
 net=Orient(kind).cuda()
 net.mean.copy_(stats['mu']);net.inv.copy_(stats['inv'])
 ema=copy.deepcopy(net).eval().requires_grad_(False)
 src=[p.detach() for p in net.parameters()];dst=list(ema.parameters())
 opt=torch.optim.AdamW(net.parameters(),lr=torch.tensor(.00001,device='cuda'),weight_decay=.02,fused=True,capturable=True)
 stat=torch.zeros(1,device='cuda')
 ids=torch.zeros(bs,dtype=torch.long,device='cuda')
 slots=[torch.empty_like(x[:bs],pin_memory=True) for _ in range(3)]
 fences=[torch.cuda.Event() for s in slots]
 buf=torch.empty_like(x[:bs],device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  val=loss(net(buf),y[ids])
  val.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();stat.add_(val.detach())
 torch.manual_seed(seed+7)
 rng=np.random.default_rng(seed)
 order=np.concatenate([rng.permutation(N) for _ in range(steps*bs//N+1)])[:steps*bs].reshape(-1,bs)
 log=[];t=time.time()
 print('start',tag,sum(p.numel() for p in net.parameters()),flush=True)
 for i,ix in enumerate(order):
  ids.copy_(torch.from_numpy(ix))
  j=i%3;fences[j].synchronize()
  torch.index_select(x,0,torch.from_numpy(ix),out=slots[j])
  buf.copy_(slots[j],non_blocking=True);fences[j].record()
  lr=.00042*min(1,(i+1)/100)*(.05+.95*math.cos(math.pi*i/steps/2)**2)
  opt.param_groups[0]['lr'].fill_(lr)
  if i<12:step()
  else:
   if i==12:
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
   graph.replay()
  if (i+1)%5==0:torch._foreach_lerp_(dst,src,max(5/(i+1),.1))
  if (i+1)%250==0:
   with torch.no_grad():
    a=torch.cat([ema(b.cuda()) for b in x[N:D].split(bs)])
    e=error(ortho(a),y[N:D])
    row=dict(step=i+1,loss=stat.item()/250,dev_loss=loss(a,y[N:D]).item(),rot=e.mean().item(),interior=e[:,30:].mean().item(),seconds=time.time()-t)
    assert np.isfinite(list(row.values())).all()
    log.append(row);stat.zero_()
    print(tag,i+1,*[round(row[k],4) for k in ('loss','dev_loss','interior','seconds')],flush=True)
 torch.save(ema.state_dict(),O/(tag+'.pt'))
 meta=dict(params=sum(p.numel() for p in net.parameters()),seed=seed,history=log,order=hashlib.sha256(order.tobytes()).hexdigest())
 (O/(tag+'.json')).write_text(json.dumps(meta,indent=2))
def choose():
 result={}
 for k in 'ABCD':
  vals=[]
  for s in seeds:
   meta=json.loads((O/f'{k}{s}.json').read_text())
   assert meta['history'][-1]['step']==steps
   vals.append(meta['history'][-1]['interior'])
  result[k]=dict(mean=float(np.mean(vals)),individual=vals,params=meta['params'])
 sel=dict(metric='dev mean SO3 degrees [1s,8s), fixed step 1500, average three seeds',scores=result,best=min(result,key=lambda k:result[k]['mean']))
 (O/'selection.json').write_text(json.dumps(sel,indent=2))
 print(sel,flush=True)
def main():
 t=time.time()
 # Data layout in raw cache: dev, test x 3, train. No test samples used here.
 indices=list(range(237,2001))+list(range(42))
 x=torch.empty((D,60,84,768),dtype=torch.float16)
 for i,j in enumerate(indices):x[i].copy_(torch.from_numpy(np.load(U/f'vj{j}.npy')).view(60,84,768))
 stats=torch.load(L/'k6_space_grid_203.pt',map_location='cpu',weights_only=True)
 y=labels()[:D].cuda()
 print('loading',time.time()-t,flush=True)
 for s in seeds:
  for k in 'ABCD':
   if not (O/f'{k}{s}.json').exists():
    train(k,s,x,y,stats)
    torch.cuda.empty_cache()
 choose()
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):main()
