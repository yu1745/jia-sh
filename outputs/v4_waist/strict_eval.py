from waist import *
OUT=HERE/'strict_kpop'
OUT.mkdir(exist_ok=True)
audit=np.loadtxt(HERE/'quarantine.csv',delimiter=',')
keep=(audit[:,2]==0)&(audit[:,3]<10)

from predict import convert
from infer import forward,combine
@torch.inference_mode()
def run():
 data=np.load(P/'labels.npz')
 D=int(data['dev_end'])
 ix=D+np.flatnonzero(keep[D:]);print(len(ix))
 x=read(data['idx'][ix])
 y=torch.tensor(labels(data)[ix])
 real=torch.load(CACHE/'real.pt',weights_only=True,map_location='cpu')
 results={}
 for name,model,home in [('v4',Original(),HERE.parent/'semantic_v4'),('first',Model(),HERE),('initial_clean',Model(),HERE/'clean_kpop'),('waist',Model(),OUT)]:
  model.load_state_dict(torch.load(home/'best.pt',map_location='cpu',weights_only=True))
  model.eval().cuda()
  z=forward(model,x)
  scores=quality(decode(z,model.mix.cpu()),y[:,:,:40])
  res={'test':scores.tolist()}
  if name!='v4':
   for k,key in enumerate(extra):
    pred=z[:,:,34+k];g=y[:,:,40+k];hit=g.abs()>=.35;act=pred.abs()>=.35
    correct=act&hit&(pred*g>0)
    res[key]=dict(active=int(hit.sum()),mae=float((pred-g).abs().mean()),active_mae=float((pred-g).abs()[hit].mean()),recall=float(correct.sum()/hit.sum().clamp_min(1)),precision=float(correct.sum()/act.sum().clamp_min(1)))
  pred=combine(forward(model,real).numpy(),888,np.arange(0,649,72))
  q,a=convert(torch.tensor(pred[:,:34],dtype=torch.float32))
  if name=='v4':
   old=np.load(HERE.parent/'vision191/v4.npz')
   print('replay',abs(q-old['q']).max())
  else:
   q=np.c_[q,pred[:,34:36].clip(-1,1),pred[:,36:].clip(0,1)]
  np.savez(OUT/(name+'_real.npz'),q=q,axes=a)
  print(name,scores.tolist(),flush=True)
  for t in (2,12.8,14,16.5,17.57):
   i=round(t*30)
   print(t,a[i,4].round(2),q[i,[4,5,6,13]+([] if name=='v4' else [32,33,34,35])].round(3))
  results[name]=res
 (OUT/'result.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
