from dual_train import *
from infer import combine
import subprocess
def wrap(x):return (x+180)%360-180
def metrics(z,y):
 mat=torch.tensor(mix)
 d=decode(z,mat)
 a=torch.atan2(d[:,:,5],d[:,:,6]).rad2deg().numpy()
 b=torch.atan2(z[:,:,32],z[:,:,33]).rad2deg().numpy()
 t=target(y[:,:,:40]);g=torch.atan2(t[:,:,5],t[:,:,6]).rad2deg().numpy()
 u=wrap(g[:,6:]-g[:,:-6]);v=wrap(a[:,6:]-a[:,:-6])
 quiet=abs(u)<3;turn=(abs(u)>=20)&(abs(u)<120)
 r=dict(quality=quality(d,y[:,:,:40]).tolist(),false10=float((abs(v[quiet])>=10).mean()),motion=float(abs(wrap(v-u)[turn]).mean()) if turn.any() else None)
 for key,k,j in [('twist',13,13),('bend',4,4),('lumbar',35,41),('push',36,42)]:
  p=z[:,:,k];h=y[:,:,j];active=h.abs()>=.35;hit=(p.abs()>=.35)&(p*h>0)&active
  r[key]=[int(active.sum()),float(abs(p-h)[active].mean()) if active.any() else None,float(hit.sum()/active.sum().clamp_min(1)),float(hit.sum()/(p.abs()>=.35).sum().clamp_min(1))]
 r['base_swing']=float(np.mean(np.std(np.unwrap(b,period=360),axis=1)))
 r['final_swing']=float(np.mean(np.std(np.unwrap(a,period=360),axis=1)))
 return r
@torch.no_grad()
def run():
 enc=reproduce.core()
 starts=np.arange(0,649,72)
 src=Path.home()/'Downloads/视觉.mp4'
 rgb=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(src),'-vf','scale=224:346:flags=area,pad=224:384:0:19:color=0x808080','-frames:v','888','-pix_fmt','rgb24','-an','-f','rawvideo','-']),'u1').reshape(888,384,224,3).copy()
 for j,i in enumerate(starts):
  if not (store/f'r{j}.pt').exists():cacheone(enc,rgb[i:i+240],f'r{j}')
 models={};cores={'base':enc}
 for tag in ['base','control','synth','vit2','vit4']:
  m=new().eval()
  if tag!='base':
   z=torch.load(dest/f'{tag}.pt',map_location='cpu',weights_only=True)
   m.load_state_dict(z['model'])
   if z['tail']:
    cores[tag]=copy.deepcopy(enc)
    cores[tag].load_state_dict(z['tail'],strict=False)
  models[tag]=m
 preds={k:[] for k in models}
 ids=[*test,*[f's{i}' for i in range(32,40)],*[f'r{i}' for i in range(10)]]
 for j,i in enumerate(ids):
  if j%20==0:print(j,flush=True)
  ff={k:feat(e,i) for k,e in cores.items()}
  for k,m in models.items():preds[k].append(m(ff.get(k,ff['base']))[0].cpu())
 for k,ls in preds.items():torch.save(torch.cat(ls),dest/f'{k}_pred.pt')
 results={}
 for k,ls in preds.items():
  z=torch.cat(ls)
  torch.save(z,dest/f'{k}_pred.pt')
  r=metrics(z[:159],torch.tensor(labels(data)[test]))
  r['synth']=metrics(z[159:167],torch.tensor(np.stack([np.load(store/f'y{i}.npy') for i in range(32,40)])))
  raw=combine(z[167:].numpy(),888,starts)
  q,a=convert(torch.tensor(raw[:,:34],dtype=torch.float32))
  r['real']=[float(np.mean(abs(wrap(np.diff(a[:,5]))))*30),float(q[60,13]),float(q[527,6]),float(a[527,4])]
  results[k]=r
  print(k,r['quality'],r['real'],flush=True)
 (dest/'results.json').write_text(json.dumps(results,indent=2))
run()
