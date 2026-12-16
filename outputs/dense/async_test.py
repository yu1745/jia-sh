from stress_dense import *
import evaluate_dense as ev
@torch.inference_mode()
def run():
 x,loc,ids=bank('test')
 ix=torch.arange(len(loc),device='cuda')
 out={};pred={}
 for part in [False,True]:
  ev.PART=part;m=ev.load(240);r={}
  off=torch.arange(-24,25,8,device='cuda')[None].float()
  def get(delta):
   sets=[]
   for mid in loc.split(128):
    a=frames(x,mid,240)
    if delta:
     for side,sg in [(0,-1),(1,1)]:
      tmp=frames(x,mid,240,shift=delta*sg)
      v=[7+side,9+side]
      a[:,:,v]=tmp[:,:,v]-tmp[:,:,5+side:6+side]+a[:,:,5+side:6+side]
    sets.append(interp(m(a),off))
   return torch.cat(sets)
  ref=get(0).flatten(0,1)
  for delta in [3,6,9,12]:
   y=[]
   for direction in (1,-1):
    q=get(delta*direction)[:,3]
    y.append(((q@ref.T).argmax(1)==ix*7+3).float().cpu().numpy())
   pred[part,delta]=np.mean(y,0)
   r[delta]=np.mean(y).item()
  out[str(part)]=r
  print(part,r)
 rng=np.random.default_rng(2026)
 keys=np.unique(ids[:,0])
 draw=rng.integers(len(keys),size=(5000,len(keys)))
 total=np.array([(ids[:,0]==k).sum() for k in keys])[draw].sum(1)
 for d in [3,6,9,12]:
  diff=pred[True,d]-pred[False,d]
  sums=np.array([diff[ids[:,0]==k].sum() for k in keys])
  out[d]=np.quantile(sums[draw].sum(1)/total,[.025,.975]).tolist()
 (H/'async.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
