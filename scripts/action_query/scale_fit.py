"""GridRoll learning curves. Same init, optimizer, loss, batch size and validation as roll8_grid."""
from action_cache_paths import action_cache
from roll8_grid import GridRoll,pred,pool,torch,np,copy,json,dest as old
from roll8_data import store as src
from pathlib import Path
import time,sys
out=old.parent/'roll_scale'
cache=action_cache('roll_scale')
for d in [out,cache]:d.mkdir(exist_ok=True,parents=True)
families=('steps','squat','arms')
seeds=(11,23,37)
# Interleave families. Prefix of 448 pairs is the fixed 5x subset.
order=np.stack([np.random.default_rng(4900+i).permutation(336)*3+i for i in range(3)],1).flatten().tolist()
plans={'B':(0,3000),'C':(448,3000),'D':(1008,6000)}
def make_base():
 for j in range(144):
  f=cache/f'base{j}.npz'
  if f.exists():continue
  rows=[]
  for i in [2*j,2*j+1]:
   with np.load(src/f'{i}.npz') as a:
    z=pool(torch.from_numpy(a['z']).cuda())[0].cpu().numpy()
    rows.append((z,a['y'][:,0]*2-1,a['yaw'],a['body'],a['crop']))
  tmp=f.with_suffix('.tmp.npz')
  np.savez(tmp,**{k:np.stack(v) for k,v in zip(('x','y','yaw','body','crop'),zip(*rows))})
  tmp.replace(f)

def read(files,device='cpu'):
 n=2*len(files)
 x=torch.empty((n,30,84,768),device=device,dtype=torch.float16)
 y=[];v=[];b=[];c=[]
 for j,file in enumerate(files):
  with np.load(file) as a:
   x[j*2:j*2+2].copy_(torch.from_numpy(a['x']))
   y.extend(a['y']);v.extend(a['yaw']);b.extend(a['body']);c.extend(a['crop'])
 yy=torch.as_tensor(np.array(y),device='cuda',dtype=torch.float32)
 assert yy.abs().max()<=1 and (yy[::2]+yy[1::2]).abs().max()<.01
 return x,yy,torch.as_tensor(np.array(v),device='cuda',dtype=torch.float32),np.array(b),np.array(c)

def dataset(extra):
 make_base()
 files=[cache/f'base{i}.npz' for i in range(112)]+[cache/f'p{i}.npz' for i in order[:extra]]
 x,y,v,b,c=read(files,'cuda' if extra==0 else 'cpu')
 assert not set(b)&{'02','04'}
 dev,dy,*_=read([cache/f'base{i}.npz' for i in range(112,128)],'cuda')
 return x,y,v,dev,dy

def snapshot(m,grad=False):
 return torch.cat([(p.grad if grad else p.detach()).flatten() for p in m.parameters()])
def train(tag,seed,ds,steps):
 x,y,v,dev,dy=ds
 folder=out/tag;folder.mkdir(exist_ok=True)
 file=folder/f'{seed}.pt'
 if file.exists():return
 torch.manual_seed(seed)
 m=GridRoll().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.00045,weight_decay=.03,fused=True)
 initial=last=snapshot(m);indices={}
 start=0
 for n,p in m.named_parameters():
  indices.setdefault(n.split('.')[0],[]).append((start,start+p.numel()))
  start+=p.numel()
 parts={k:torch.cat([torch.arange(a,b,device='cuda') for a,b in r]) for k,r in indices.items()}
 def fmt(update,grad,current):
  r={}
  for k,ix in parts.items():
   g=grad[ix]
   r[k]=[float(g.norm()),float((current[ix]-initial[ix]).norm()/initial[ix].norm()),float(update[ix].norm()),float((g.abs()<1e-8).float().mean())]
  return r
 best=99;chosen=0;t=time.perf_counter();path=initial.new_zeros(())
 # Dense contiguous staging keeps the large runs off VRAM.
 host=torch.empty((10,*x.shape[1:]),dtype=x.dtype,pin_memory=True) if not x.is_cuda else None
 with (folder/f'{seed}.jsonl').open('w') as f:
  for step in range(1,steps+1):
   ids=(2*torch.randint(len(x)//2,(5,1),device='cuda')+torch.arange(2,device='cuda')).flatten()
   if host is not None:
    torch.index_select(x,0,ids.cpu(),out=host)
    batch=host.cuda()
   else:batch=x[ids]
   m.train();opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):p=m(batch)
   target=y[ids];err=p-target
   loss=(err.square()*(1+target.abs())*(1+v[ids].deg2rad().sin().square())).mean()
   loss+=.35*(err[::2]-err[1::2]).square().mean()+.25*(err[:,6:]-err[:,:-6]).square().mean()+.2*p.diff(dim=1).square().mean()
   loss.backward()
   if step%100==0:grad=snapshot(m,True)
   torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
   current=snapshot(m);update=current-last;path+=update.norm();last=current
   if step%75==0 or step%100==0:
    d=float((pred(m,dev)-dy).abs().mean()*25)
    row=dict(step=step,val=d,loss=float(loss.detach()),elapsed=round(time.perf_counter()-t,2))
    if step%100==0:
     row.update(layers=fmt(update,grad,current),path_ratio=float(path/(current-initial).norm()),
                train_probe=float((pred(m,x[:32].cuda())-y[:32]).abs().mean()*25))
    if step%75==0 and d<best:
     best=d;chosen=step;state=copy.deepcopy(m.state_dict())
    f.write(json.dumps(row)+'\n');f.flush()
    if step%300==0:print(tag,seed,step,round(d,3),chosen,round(best,3),row['elapsed'],flush=True)
    if step in [600,3000,6000]:
     torch.save(state,folder/f'{seed}_best{step}.pt')
     torch.save(m.state_dict(),folder/f'{seed}_last{step}.pt')
 tmp=file.with_suffix('.tmp')
 torch.save(state,tmp);tmp.replace(file)
 print(tag,seed,'best',chosen,best,flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 for tag in sys.argv[1:]:
  extra,steps=plans[tag]
  print(tag,len(order[:extra]),'building',flush=True)
  data=dataset(extra)
  for s in seeds:train(tag,s,data,steps)
  del data
