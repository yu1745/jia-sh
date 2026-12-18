from strict_eval import *
def wrap(x):return (x+180)%360-180
@torch.inference_mode()
def run():
 data=np.load(P/'labels.npz')
 D=int(data['dev_end']);ix=D+np.flatnonzero(keep[D:])
 x=read(data['idx'][ix]);y=torch.tensor(labels(data)[ix])
 t=target(y[:,:,:40]);g=torch.atan2(t[:,:,5],t[:,:,6]).rad2deg().numpy()
 results={}
 for name,model,home in [('v4',Original(),HERE.parent/'semantic_v4'),('first',Model(),HERE),('strict',Model(),OUT),('strong',Model(),HERE/'strong_kpop')]:
  model.load_state_dict(torch.load(home/'best.pt',map_location='cpu',weights_only=True))
  a=decode(forward(model.cuda().eval(),x),model.mix.cpu())
  p=torch.atan2(a[:,:,5],a[:,:,6]).rad2deg().numpy()
  m=[abs(wrap(p-g)).mean()]
  for k in [6,15]:
   u=wrap(g[:,k:]-g[:,:-k]);v=wrap(p[:,k:]-p[:,:-k])
   quiet=abs(u)<3;turn=(abs(u)>=20)&(abs(u)<120)
   m.extend([abs(u[turn]).mean(),(v[turn]*np.sign(u[turn])).mean(),abs(wrap(v-u)[turn]).mean(),abs(v[quiet]).mean(),(abs(v[quiet])>=10).mean()*100])
  results[name]=np.asarray(m).tolist()
  print(name,np.round(m,3))
 (OUT/'yaw_metrics.json').write_text(json.dumps(results))
run()
