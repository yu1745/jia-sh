"""Reproduce the spatial head with paired seeds, changing only loss weights."""
from roll_spatial import Spatial,torch,np,grid,dest,d,seeds
from roll_data import sample,cache
from natural import sample as neutral,cache as ncache,g
from rig import Rig
from functools import lru_cache
import json
folder=dest.parent/'roll_view'
folder.mkdir(exist_ok=True)
class Bones:
 @lru_cache(None)
 def load(self,body):return Rig(g.root/'work/rocket'/f'{body}.glb'),None

def views():
 ren=Bones()
 rows=[]
 for i in range(120):
  if i<64:
   c,v,roll=sample(ren,i,geometry=True)
   with np.load(cache/f'{i}.npz') as data:assert np.allclose(data['roll'],roll,atol=.001)
  else:c,v=neutral(ren,i-64,geometry=True)
  angle=np.arctan2(-v[:,2],v[:,0])-c['theta']
  rows.extend(np.angle(np.exp(1j*angle.reshape(12,20)[:,8:12]).mean(1)))
 return np.array(rows)
def run():
 torch.set_num_threads(4)
 yaw=views()
 xx=[];yy=[]
 for i in range(120):
  with np.load((cache/f'{i}.npz') if i<64 else (ncache/f'{i-64}.npz')) as a:
   xx.append(grid(torch.from_numpy(a['z'] if i<64 else a['z'][0]).cuda()))
   yy.append(a['y'][:,4]*2-1 if i<64 else np.zeros(12,'f'))
 x=torch.cat(xx);y=torch.tensor(np.concatenate(yy),device='cuda')
 v=torch.tensor(yaw,device='cuda',dtype=torch.float32)
 weights={'C':torch.ones_like(v),'off':1+2*torch.clamp((v.abs().rad2deg()-15)/45,0,1),'side':1+2*v.sin().square()}
 results={}
 for k,w in weights.items():
  preds=[]
  for s in seeds:
   torch.manual_seed(s)
   m=Spatial().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00065,weight_decay=.04,fused=True)
   for step in range(401):
    ix=torch.cat([torch.randint(288,(16,)),384+torch.randint(264,(4,))])
    idx=(2*ix[:,None]+torch.arange(2)).flatten().cuda()
    pred=m(x[idx]);err=pred-y[idx]
    scale=w[idx]/w[idx].mean()
    pair=(scale[::2]+scale[1::2])*.5
    loss=(scale*err.square()).mean()+.25*(pair*(err[::2]-err[1::2]).square()).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   torch.save(m.state_dict(),folder/f'{k}{s}.pt')
   with torch.no_grad():preds.append(m.eval()(x).cpu().numpy()*25)
   print(k,s,flush=True)
  results[k]=np.stack(preds)
  if k=='C':print('reproduction max diff',abs(results[k][:,:1296]-np.load(dest/'spatial.npz')['p']).max(),flush=True)
  np.savez(folder/'pred.npz',yaw=np.degrees(yaw),target=y.cpu().numpy()*25,**results)
  evaluate()
def evaluate():
 z=np.load(folder/'pred.npz')
 a=abs(z['yaw']);t=z['target'];test=(np.arange(len(a))>=576)&(np.arange(len(a))<768)
 stats={}
 for label,idx in [('all',test),('front',test&(a<30)),('oblique',test&(a>=30)&(a<60)),('side',test&(a>=60)&(a<120)),('back',test&(a>=120)),('nonfront',test&(a>=30)),('neutral',np.arange(len(a))>=1344)]:
  scores=stats[label]={'n':int(idx.sum())}
  for k in ['C','off','side']:
   if k not in z:continue
   p=z[k].mean(0);active=idx&(abs(t)>=5)
   scores[k]=[round(float(abs(p[idx]-t[idx]).mean()),3),round(float((p[active]*t[active]>0).mean()),3) if active.any() else None]
  print(label,scores,flush=True)
 (folder/'metrics.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
