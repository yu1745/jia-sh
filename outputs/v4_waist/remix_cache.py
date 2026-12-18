from remix import *
import csv
sys.path.insert(0,str(R/'checkpoint'))
import reproduce,torch
def audit_plan():
 rows=[];ys=[]
 for i in range(4096):
  c,a,y,m=fetch(i)
  assert m['id']!=m['source'] and m['i']==i and np.isfinite(y).all()
  rows.append(m);ys.append(y)
 assert len(set(m['hash'] for m in rows))==4096
 assert not set(lab['ids'][1196:])&{k for m in rows for k in (m['id'],m['source'])}
 with (path/'manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 np.save(folder/'labels.npy',np.stack(ys))
 print(len(set(m['id'] for m in rows)),len(set(m['source'] for m in rows)),sum(m['active'] for m in rows),max(m['slip'] for m in rows),max(m['gap'] for m in rows),flush=True)
@torch.inference_mode()
def run():
 enc=reproduce.core();ren=Renderer(indoor=True)
 t0=time.time();done=0
 for i in range(4096):
  target=folder/f'{i}.npy'
  if target.exists():continue
  c,a,y,m=fetch(i)
  rgb=ren.render(c,data=a)
  x=reproduce.features_rgb(enc,rgb).cpu()[0].numpy()
  assert x.shape==(60,84,768) and np.isfinite(x).all()
  np.save(folder/'next.npy',x);(folder/'next.npy').replace(target)
  done+=1
  if i%32==31 or done==1:print(i+1,round(time.time()-t0,2),round(done/(time.time()-t0),3),flush=True)
if __name__=='__main__':
 while not (folder/'4095.npz').exists():time.sleep(2)
 audit_plan();run()
