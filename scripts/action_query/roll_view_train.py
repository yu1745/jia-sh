from roll_view_loss import folder,grid,cache,ncache,np,torch,Spatial,seeds
from roll_crops import store
import json,time,sys
def read(i):
 with np.load((cache/f'{i}.npz') if i<64 else (ncache/f'{i-64}.npz')) as a:
  return grid(torch.from_numpy(a['z'] if i<64 else a['z'][0]).cuda())
def get(i):
 path=store/f'{i}.npz'
 for _ in range(600):
  if path.is_file():break
  time.sleep(1)
 with np.load(path) as a:return torch.from_numpy(a['z']).cuda().float()
def train():
 z=np.load(folder/'pred.npz')
 v=torch.tensor(z['yaw'],device='cuda').float().deg2rad()
 y=torch.tensor(z['target'],device='cuda').float()/25
 x=torch.zeros((1440,12,7,64*12),device='cuda')
 close=torch.zeros_like(x)
 for i in [*range(48),*range(64,108)]:
  x[12*i:12*i+12]=read(i)
  close[12*i:12*i+12]=get(i)[-1]
 for k,w in [('view',torch.ones_like(v)),('mix',1+2*v.sin().square())]:
  for s in seeds:
   torch.manual_seed(s)
   m=Spatial().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00065,weight_decay=.04,fused=True)
   rng=torch.Generator().manual_seed(s+805)
   for step in range(401):
    ix=torch.cat([torch.randint(288,(16,)),384+torch.randint(264,(4,))])
    idx=(2*ix[:,None]+torch.arange(2)).flatten().cuda()
    zoom=(torch.rand(20,generator=rng)<.5).repeat_interleave(2).cuda()
    pred=m(torch.where(zoom[:,None,None,None],close[idx],x[idx]));err=pred-y[idx]
    scale=w[idx]/w[idx].mean()
    pair=(scale[::2]+scale[1::2])*.5
    loss=(scale*err.square()).mean()+.25*(pair*(err[::2]-err[1::2]).square()).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   torch.save(m.state_dict(),folder/f'{k}{s}.pt')
   print('trained',k,s,flush=True)
def heads(k):
 models=[]
 for s in seeds:
  m=Spatial()
  m.load_state_dict(torch.load(folder/f'{k}{s}.pt',map_location='cpu',weights_only=True))
  models.append(m.cuda().eval())
 return models
@torch.inference_mode()
def evaluate():
 z=np.load(folder/'pred.npz')
 ids=[*range(48,64),*range(112,120)]
 ix=np.concatenate([np.arange(i*12,i*12+12) for i in ids])
 x=torch.cat([torch.cat([read(i)[None],get(i)]) for i in ids],1)
 t=z['target'][ix];a=abs(z['yaw'][ix])
 stats={}
 allp={}
 for k in ['C','off','side','view','mix']:
  if not (folder/f'{k}37.pt').exists():continue
  models=heads(k)
  p=torch.stack([m(x.flatten(0,1)) for m in models]).mean(0).reshape(3,-1).cpu().numpy()*25
  if k=='C':assert np.max(abs(p[0]-z['C'].mean(0)[ix]))<.01
  allp[k]=p
  test=np.arange(len(t))<192
  scores=stats[k]={}
  for label,idx in [('all',test),('front',test&(a<30)),('oblique',test&(a>=30)&(a<60)),('side',test&(a>=60)&(a<120)),('back',test&(a>=120)),('zero',~test)]:
   active=idx&(abs(t)>=5)
   scores[label]=dict(mae=abs(p[:,idx]-t[idx]).mean(1).round(3).tolist(),direction=(p[:,active]*t[active]>0).mean(1).round(3).tolist() if active.any() else None)
  print(k,scores['all'],'zero',scores['zero'],flush=True)
 (folder/'visibility.json').write_text(json.dumps(stats,indent=2))
 np.savez(folder/'visibility.npz',target=t,yaw=a,**allp)
if __name__=='__main__':
 torch.set_num_threads(4)
 if '--eval' not in sys.argv:train()
 evaluate()
