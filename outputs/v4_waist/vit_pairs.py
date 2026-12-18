from remix import *
import csv
sys.path.insert(0,str(R/'checkpoint'))
import reproduce,torch
vp=H/'vit_probe';vp.mkdir(exist_ok=True)
vc=P/'vit_probe';vc.mkdir(exist_ok=True)
def plan():
 rows=list(csv.DictReader(open(path/'manifest.csv',encoding='utf-8-sig')))
 rng=np.random.default_rng(763)
 pool=[row for row in rows if int(row['active'])>=20]
 rng.shuffle(pool);chosen=[];used=set()
 for r in pool:
  if int(r['id']) in used:continue
  if len(chosen)>=32 and int(r['source']) in held:continue
  chosen.append(int(r['i']));used.add(int(r['id']));used.add(int(r['source']))
  if len(chosen)==32:held=used.copy()
  if len(chosen)==128:break
 assert len(chosen)==128
 return chosen
idx=torch.arange(120).reshape(-1,10,6).transpose(1,2).reshape(-1).argsort().cuda()
def grid(z):
 z=z.reshape(120,24,14,768)
 # Fixed central bands; no joint coordinates or labels enter the probes.
 return torch.stack([z[:,i:i+4,j:j+4].float().mean((1,2)) for i in [9,13] for j in [3,7]],1)
def hook(k):
 def grab(m,args,output):
  z=output[0].reshape(120,336,768).index_select(0,idx)
  batch[k]=grid(torch.nn.functional.layer_norm(z.float(),(768,))).half()
 return grab
batch={}
@torch.inference_mode()
def encode(rgb):
 f=reproduce.features_rgb(enc,rgb).reshape(60,12,7,768)
 batch['pool']=torch.stack([f[:,i:i+2,j:j+2].float().mean((1,2)) for i in [4,6] for j in [2,4]],1).half()
 z=torch.from_numpy(rgb).cuda().reshape(120,2,384,224,3).float().mean((1,4))
 batch['rgb']=torch.nn.functional.avg_pool2d(z[:,None,96:288,16:208],6).flatten(1).half()
 return {k:x.cpu().numpy() for k,x in batch.items()}
def save(n,c,a,b):
 out={}
 for name,v in [('a',a),('b',b)]:
  j=positions(c,v)[0]
  out[name+'target']=pd.labels(j,slice(0,240),c['theta'])[:,13]
  for k,x in encode(ren.render(c,data=v)).items():out[name+k]=x
 out['angle']=np.rad2deg((rot(b,13)*rot(a,13).inv()).as_rotvec()[:,1])
 np.savez(vc/'tmp.npz',**out);(vc/'tmp.npz').replace(vc/f'{n}.npz')
if __name__=='__main__':
 enc=reproduce.core();ren=Renderer(indoor=True)
 for k in [4,8,12]:enc.blocks[k-1].register_forward_hook(hook(str(k)))
 enc.norms_block[-1].register_forward_hook(lambda m,a,o:batch.update({'norm':grid(o.reshape(120,336,768).index_select(0,idx)).half()}))
 ids=plan()
 (vp/'selection.json').write_text(json.dumps(ids))
 for n,i in enumerate(ids):
  if (vc/f'{n}.npz').exists():continue
  c,b,y,meta=fetch(i);a=motion(c)
  save(n,c,a,b)
  if n%8==7 or n==0:print(n+1,i,flush=True)
