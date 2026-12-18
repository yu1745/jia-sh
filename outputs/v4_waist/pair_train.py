from restart_train import *
from pair_data import P,F
from restart_heads import variants
z=np.load(P/'data.npz')
sel=z['sel'];N=len(ix)
y=np.concatenate([z['y'],z['y'][sel]])
weights={'unified':0.,'augment':0.,'match':1.,'strong':4.}
features='--features' in sys.argv
offsets='--offsets' in sys.argv
factorial='--factorial' in sys.argv
if factorial:
 features=True
 weights=dict.fromkeys(('control','contrast','means','both'),0.)
 P=P/'factorial';P.mkdir(exist_ok=True)
elif offsets:
 features=True
 weights=dict.fromkeys(variants,0.)
 P=P/'offsets';P.mkdir(exist_ok=True)
elif features:
 weights={'pre':0.,'pre_var':.06,'late':0.,'late_var':.06}
 P=P/'features';P.mkdir(exist_ok=True)

def contrast_loss(v,target):
 # Each eligible pair appears once. A constant shift cancels.
 def differences(a):
  t=a.reshape(len(a),30,8).mean(2)
  return t[:,:,None]-t[:,None,:]
 d=differences(target)
 mask=d>=.20
 per=torch.nn.functional.huber_loss(differences(v),d,delta=.2,reduction='none')
 return ((per*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)).mean()

def align(m,x,k):
 m.eval()
 h=m(x,feature='late' if offsets or factorial else k.split('_')[0]).float()
 m.train()
 diff=(h[:4]-h[4:]).square().mean()
 # Require temporal variation within each clip so appearance offsets cannot satisfy it.
 sd=(h.var(dim=1,unbiased=False)+1e-4).sqrt()
 penalty=(.35-sd).relu().mean()
 loss=.03*diff+weights[k]*penalty
 if k in ('means','both'):
  levels=m.net[-1](h.transpose(1,2)).sigmoid().mean((1,2))
  loss=loss+2*(levels[:4]-levels[4:]).square().mean()
 return loss,torch.stack([diff,sd.mean(),penalty]).detach()
def run(ds,seed):
 gen=torch.Generator().manual_seed(seed+122)
 order=torch.randint(193,N,(600,24),generator=gen)
 pair=torch.randint(34,len(sel),(600,4),generator=gen)
 src=torch.from_numpy(sel)[pair]
 idx=torch.cat([order,src,pair+N],1).view(-1,8)
 assert (idx>=193).all() and (src>=193).all()
 assert np.array_equal(y[src.numpy()],y[pair.numpy()+N])
 gt=torch.tensor(y,device='cuda')
 oi=idx.cuda()
 ms={};opts={};best={};save={};hist={}
 for k in weights:
  if (P/f'{k}_{seed}.json').exists():continue
  torch.manual_seed(seed)
  ms[k]=model(k if offsets else 'open').cuda()
  opts[k]=torch.optim.AdamW(ms[k].parameters(),lr=.0005,fused=True)
  hist[k]=[];best[k]=-1e8
 if not ms:return
 start=time.time()
 accum={k:torch.zeros(3,device='cuda') for k in ms}
 for n,x in enumerate(inp(ds,idx.numpy())):
  step=n//4+1;j=n%4
  if n<4:assert torch.equal(x.cpu(),ds[idx[n]])
  t=gt[oi[n]]
  for k,m in ms.items():
   if j>=2 and j!=(2 if k=='unified' else 3):continue
   if j==0:opts[k].zero_grad(set_to_none=True)
   torch.manual_seed(seed*10000+(step-1)*3+min(2,j))
   pred=m(x)
   loss=err(pred,t,'open')
   if k in ('contrast','both'):loss=loss+contrast_loss(pred,t[:,:,0])
   if k=='calibrate':
    m.eval()
    with torch.no_grad():h=m(x,feature='pre')
    m.train()
    loss=loss+(m.baseline(h).flatten()-t[:,:,0].mean(1)).square().mean()
   if j==3 and features:
    extra,stats=align(m,x,k)
    accum[k]+=stats
    loss=loss+extra
   elif j==3 and weights[k]:
    # Compare deterministic outputs; keep gradients for both views.
    m.eval();v=m(x);m.train()
    loss=loss+weights[k]*(v[:4]-v[4:]).square().mean()
   (loss/3).backward()
   if j>=2:opts[k].step()
  if j==3 and step%50==0:
   a=infer(ms,ds[159:193]);b=infer(ms,ds[N:N+34])
   for k,m in ms.items():
    q=info(a[k],y[159:193])
    gap=float(abs(a[k]-b[k]).mean())
    sc=criterion(q)
    assert np.isfinite(sc)
    hist[k].append(dict(step=step,score=sc,gap=gap,**q))
    if features:
     hist[k][-1]['pair_mse_sd_shortfall']=(accum[k]/50).tolist()
     accum[k].zero_()
    if sc>best[k]:best[k]=sc;save[k]=(step,copy.deepcopy(m.state_dict()),a[k],b[k])
    m.train()
   print(seed,step,round(time.time()-start,1),[(k,round(v[-1]['score'],3),round(v[-1]['gap'],3)) for k,v in hist.items()],flush=True)
 for k,m in ms.items():m.load_state_dict(save[k][1])
 test=infer(ms,ds[:159])
 for k in ms:
  at,state,a,b=save[k];tag=P/f'{k}_{seed}'
  torch.save(state,tag.with_suffix('.pt'))
  np.savez(tag.with_suffix('.npz'),dev=a,alt=b,test=test[k])
  tag.with_suffix('.json').write_text(json.dumps(dict(step=at,history=hist[k]),indent=2))
if __name__=='__main__':
 ds=torch.empty((len(y),60,336,768),dtype=torch.float16)
 for i in range(len(y)):
  f=C/'B20'/f'{ix[i]}.npy' if i<N else F/f"{sel[i-N]}_{z['wear'][i-N]}.npy"
  for _ in range(240):
   if f.exists():break
   time.sleep(1)
  ds[i].copy_(torch.from_numpy(np.load(f)))
  if i%250==0:print('load',i,flush=True)
 for seed in seeds:run(ds,seed)
