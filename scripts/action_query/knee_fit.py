from knee_features import d,src,model,seeds,torch,np,videos
from knee_targets import compute
import json
torch.set_num_threads(4)
dest=src.parent/'knee'
dest.mkdir(exist_ok=True)
y=torch.tensor(np.load(d/'targets.npy'),dtype=torch.float32)
train=torch.cat([torch.arange(2880),torch.arange(3840,4896)])
dev=torch.cat([torch.arange(2881,3072,2),torch.arange(4896,4992)])
with np.load(d/'synthetic.npz') as f:x=torch.tensor(f['x'])
with np.load(d/'steps.npz') as f:
 x=torch.cat([x,torch.tensor(f['x'])],1)
 y=torch.cat([y,torch.tensor(compute(f['f']),dtype=torch.float32)],1)
y=torch.cat([y,y[-1:]])
tags=['control','angle','both','step']
def fit(s,X):
 m=model(s)
 head=m.head[1]
 w0=torch.cat([head.weight[1],head.bias[1:2]]).detach()
 w=w0.repeat(4,1).requires_grad_()
 opt=torch.optim.Adam([w],lr=.003)
 A=torch.cat([X,torch.ones(len(X),1)],dim=1)
 best=torch.full((4,),1e9);save=w.detach().clone()
 for i in range(400):
  p=(w@A.T).sigmoid()
  err=(p-y).square()
  loss=.5*err[:,:2880].mean(1)+.5*err[:,3840:4896].mean(1)+.0003*(w-w0).square().sum(1)
  loss[3]+=.4*err[3,5184:5376].mean()
  if i%10==0:
   with torch.no_grad():
    mae=(p[:,dev]-y[:,dev]).abs().mean(1)
    mae[3]+=.4*(p[3,5376:5400]-y[3,5376:5400]).abs().mean()
    save[mae<best]=w[mae<best];best=torch.minimum(best,mae)
  opt.zero_grad();loss.sum().backward();opt.step()
 for i,tag in enumerate(tags):
  with torch.no_grad():
   head.weight[1].copy_(save[i,:-1]);head.bias[1].copy_(save[i,-1])
  torch.save(m.state_dict(),dest/f'{tag}{s}.pt')
 return save
ws=torch.stack([fit(s,X) for s,X in zip(seeds,x)])
def predict(key):
 with np.load(d/f'{key}.npz') as f:
  X=torch.from_numpy(f['x']);p=f['p'].mean(0)
  hat=(torch.bmm(ws[:,:,:-1],X.transpose(1,2))+ws[:,:, -1:]).sigmoid().mean(0).numpy()
 return np.vstack([p,hat])
pred=predict('synthetic')
report={'models':['natural',*tags]}
for idx in range(5):
 a=pred[idx,4992:].reshape(8,2,12)
 print(idx,'walk',a[:,:,2:6].mean(),'hold',a[:,:,7].mean(),'other',a[:,:,6::2].mean())
extra=predict('steps')[:,216:].reshape(5,-1,3)
report['test']={'walk':pred[:,4992:].reshape(5,8,2,12)[:,:,:,2:6].mean((1,2,3)).tolist(),'hold':pred[:,4992:].reshape(5,8,2,12)[:,:,:,7].mean((1,2)).tolist(),'lift':extra[:,:,:2].mean((1,2)).tolist(),'squat':extra[:,:,2].mean(1).tolist()}
print(report['test'])
for key in videos:
 p=predict(key)
 orig=np.loadtxt(src/f'{key}_new.csv',delimiter=',',skiprows=1)
 assert np.allclose(orig[:,2],p[0],atol=.002)
 t=orig[:,0];stats={'mean':p.mean(1),'rate':(p>=.25).mean(1)}
 if key=='full2':
  stats.update(before=p[:,59],shot=p[:,60],step=p[:,(t>19.5)&(t<21)].mean(1))
 if key in ['red','portrait']:
  stats.update(frame=p[:,86],hold=p[:,(t>=26)&(t<34)].mean(1),stand=p[:,(t>=15)&(t<22)].mean(1))
 print(key,{k:v.round(3) for k,v in stats.items()})
 report[key]={k:v.tolist() for k,v in stats.items()}
 for index,tag in enumerate(tags,1):
  result=orig.copy();result[:,2]=p[index]
  np.savetxt(dest/f'{key}_{tag}.csv',result,delimiter=',',header='center_sec,hip,squat,arm,bend',comments='')
(dest/'report.json').write_text(json.dumps(report,indent=2))
