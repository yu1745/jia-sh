from semantic import *
from avatars import D,A
import inspect,common
def metrics(y,p):
 out={}
 for i,(name,s) in enumerate(zip(names,sizes)):
  a=y[...,i].ravel();b=p[...,i].ravel()
  h=np.bincount(a*s+b,minlength=s*s).reshape(s,s)
  f=2*h.diagonal()/np.maximum(1,h.sum(0)+h.sum(1))
  out[name]=round(float(f[h.sum(1)>0].mean()*100),3)
 out['macro']=round(np.mean(list(out.values())).item(),3)
 out['acc']=round(float((y==p).mean()*100),3)
 d=np.abs(y[...,0]-p[...,0])
 out['wrong90']=round(float((np.minimum(d,8-d)>2).mean()*100),3)
 return out
@torch.inference_mode()
def main():
 torch.set_num_threads(3)
 teacher=teacher_init();old=restore(H/'best.pt').eval();m=make()
 m.load_state_dict(torch.load(H/'sem1600.pt',map_location='cpu',weights_only=True)['state']);m.eval()
 results={}
 def run(x,j,c):
  preds=[]
  for xx in x.split(8):
   xx=xx.cuda().float()/127.5-1
   a,b,_=old(xx)
   preds.append(torch.stack([actions(*unpack(a,b,teacher)),predict(m(xx))]).cpu())
  return torch.cat([actions(j,c)[None],torch.cat(preds,1)]).numpy()
 def report(key,v):
  y,o,p=v
  results[key]=dict(pose=metrics(y,o),semantic=metrics(y,p))
  print(key,[(x['macro'],x['acc'],x['wrong90']) for x in results[key].values()],flush=True)
 jobs=json.loads((D/'jobs.json').read_text())
 n=len(jobs)//3
 ok=[i for i in range(n) if all((D/f'{a}_{i}.npy').exists() for a in A)]
 src=inspect.getsource(common.target).replace("P/'motion'","rigpath")
 vs=[]
 for k,a in enumerate(A):
  env=dict(vars(common),rigpath=D/a)
  exec(src,env);base.target=env['target']
  cs=[jobs[(k%3)*n+i] for i in ok]
  x=torch.from_numpy(np.stack([np.load(D/f'{a}_{i}.npy') for i in ok]))
  z=run(x,*base.labels(cs)[:2]);report(a,z);vs.append(z)
 base.target=common.target
 report('seen',np.concatenate(vs[:3],1));report('new',np.concatenate(vs[3:],1))
 test=np.concatenate([run(x,j,c) for x,j,c,u,ids in dataset('test',4)],1)
 report('test',test)
 np.savez_compressed(P/'sem_results.npz',avatars=np.stack(vs),test=test)
 (H/'sem_results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
