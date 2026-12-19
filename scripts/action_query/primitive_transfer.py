"""Paired adaptation on a finite sample from the open motion stream."""
from scale_eval import torch,np,GridRoll,pred,at,evaluate,ensemble,read,out,cache,seeds,json
from scale_fit import dataset
from primitive_train_stream import N,COUNT,store,dest
import time,sys
STEPS=450
def fit(seed,group,source,novel):
 folder=out/group;folder.mkdir(exist_ok=True)
 checkpoint=folder/f'{seed}.pt'
 if checkpoint.is_file():return
 x,y,v,dev,dy=source
 xx,yy,vv=novel
 torch.manual_seed(seed+60000)
 model=GridRoll()
 model.load_state_dict(torch.load(at('D',seed),map_location='cpu',weights_only=True))
 model.cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.03,fused=True)
 gen=np.random.default_rng(349801+seed)
 history=[];since=time.perf_counter()
 host=torch.empty((10,*x.shape[1:]),dtype=x.dtype,pin_memory=True)
 def indices(a):return torch.tensor((a[:,None]*2+[0,1]).ravel())
 for step in range(1,STEPS+1):
  base=indices(gen.integers(len(x)//2,size=5));new=indices(gen.integers(len(xx)//2,size=2))
  torch.index_select(x,0,base,out=host)
  target=y[base];view=v[base]
  if group=='F':
   host[6:]=xx[new];target[6:]=yy[new];view[6:]=vv[new]
  model.train();opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):p=model(host.cuda())
  err=p-target
  loss=(err.square()*(1+target.abs())*(1+view.deg2rad().sin().square())).mean()
  loss+=.35*(err[::2]-err[1::2]).square().mean()+.25*(err[:,6:]-err[:,:-6]).square().mean()+.2*p.diff(dim=1).square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%75==0:
   d=float((pred(model,dev)-dy).abs().mean()*25)
   history.append([step,d])
   print(group,seed,step,round(d,3),round(time.perf_counter()-since,2),flush=True)
 tmp=checkpoint.with_suffix('.tmp')
 torch.save(model.state_dict(),tmp);tmp.replace(checkpoint)
 (folder/f'{seed}.json').write_text(json.dumps(history))

def evaluate_transfer(tags):
 cases={'legacy':[cache/f'base{i}.npz' for i in range(128,144)],
        'combinations':[cache/f'p{i}.npz' for i in range(1008,1056)],
        'stream':[store/f'pair{i}.npz' for i in range(COUNT)]}
 report={};saves={}
 for k,files in cases.items():
  x,yy,view,b,c=read(files,'cuda')
  assert set(b)=={'02','04'}
  y=yy.cpu().numpy()*25;v=view.cpu().numpy()
  avgs={};errs={};saves[k+'_y']=y
  for tag in tags:
   arr=ensemble(tag,x)
   p=arr.mean(0)
   saves[k+'_'+tag]=p
   row=avgs[tag]=evaluate(p,y,v,c,'legacy')
   row['seeds']=[float(a) for a in abs(arr-y).mean((1,2))]
   errs[tag]=abs(p-y).reshape(-1,2,240).mean((1,2))
   print(k,tag,row['mae'],row['gain'],row['direction'],flush=True)
  report[k]=dict(metrics=avgs)
  for a,h in [('A','D'),('E','F'),('D','F')]:
   if a not in tags or h not in tags:continue
   delta=errs[a]-errs[h]
   boot=np.random.default_rng(512).choice(delta,(10000,len(delta))).mean(1)
   report[k][a+'-'+h]=[round(float(z),4) for z in [np.mean(delta),*np.percentile(boot,[2.5,97.5])]]
 suffix='' if 'F' in tags else '_interim'
 np.savez(dest/f'results{suffix}.npz',**saves)
 (dest/f'results{suffix}.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
 torch.set_num_threads(4)
 if '--early' in sys.argv:evaluate_transfer('ABC')
 else:
  base=dataset(1008)
  x,y,v,b,c=read([store/f'train{i}.npz' for i in range(N)])
  assert not set(b)&{'02','04'}
  # A fully neutral roll has no opposite intervention. Keep neutral controls in
  # evaluation, but exclude these redundant pairs from the adaptation sample.
  valid=(y[::2].abs().amax(1)>.0004).repeat_interleave(2)
  print('non-degenerate training pairs',int(valid.sum())//2,flush=True)
  x,y,v=x[valid.cpu()],y[valid],v[valid]
  train_signatures={np.rint(a*2500).astype('<i2').tobytes() for a in y.cpu().numpy()}
  assert len(train_signatures)==len(y)
  for i in range(COUNT):
   with np.load(store/f'pair{i}.npz') as data:
    assert not any(np.rint(a*2500).astype('<i2').tobytes() in train_signatures for a in data['y'])
  for s in seeds:
   for tag in 'EF':fit(s,tag,base,(x,y,v))
  del base,x
  evaluate_transfer('ABCDEF')
