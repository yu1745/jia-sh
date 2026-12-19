"""Paired synthetic motion bank. Render only sampled frames; label all 240 frames after IK."""
from scale_fit import torch,np,cache,out,order,families,pool,time,json,sys
from roll8_data import Renderer,cv2,render,encoder
import hashlib,importlib,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
generators=[importlib.import_module('combo_'+k) for k in families]
bodies=['01','03','05','07','08','09']
test_order=list(range(1008,1056))
class Selected(Renderer):
 frame_count=60
 def render(self,c,*,data=None):
  rgb=super().render(c,data=data,stride=4)
  # Fill the four legacy packing columns on each side with the adjacent background.
  rgb[:,:4]=rgb[:,4:8][:,::-1];rgb[:,-4:]=rgb[:,-8:-4][:,::-1]
  return rgb

def action(index,sign,seen=False):
 j,f=divmod(index,3)
 obj=generators[f].Combo(j,sign)
 r=np.random.default_rng(34916+index)
 body=r.choice(bodies)
 obj.bottom=int(r.integers(217,285)) if r.random()<.5 else 384
 obj.body=body if j<336 or seen else ['02','04'][(j+f)%2]
 return obj

def pair(ren,index,seen=False):
 rows=[]
 for sign in [1,-1]:
  obj=action(index,sign,seen)
  rgb,y,body=render(ren,4000+index,roll=obj)
  assert np.max(abs(obj.angle))<=23.1 and np.isfinite(obj.yaw).all()
  rows.append((rgb,obj.angle/25,obj.yaw,body,obj.bottom<384))
 assert np.max(abs(rows[0][1]+rows[1][1]))<.001
 return tuple(np.stack(a) for a in zip(*rows))

def audit():
 torch.set_num_threads(2)
 ren=Selected(indoor=True)
 rows=[];stats=[];fingerprints=set()
 try:
  for i in order+test_order:
   a=action(i,1)
   digest=hashlib.sha256(np.round(a.target,3).astype('<f4').tobytes()).hexdigest()
   if digest in fingerprints:raise RuntimeError(('repeated target',i))
   fingerprints.add(digest)
   stats.append(dict(i=i,group=families[i%3],body=str(a.body),bottom=a.bottom,peak=float(abs(a.target).max()),hash=digest))
  (out/'manifest.json').write_text(json.dumps(stats))
  for i in order[:6]+test_order[:3]:
   rgb,y,*_=pair(ren,i)
   original=Renderer.render
   class Full:
    frame_count=240
    def load(self,k):return ren.load(k)
    cache=ren.cache
    def render(self,c,*,data=None):return original(ren,c,data=data)
   full,fy,_=render(Full(),4000+i,roll=action(i,1))
   diff=np.abs(full[::4,:,4:-4].astype('i2')-rgb[0,:,:,4:-4])
   print(i,'mean abs RGB diff',diff.mean(),'max',diff.max(),'fraction >16',float((diff>16).mean()),flush=True)
   assert diff.mean()<1 and (diff>16).mean()<.01 and np.max(np.abs(fy[:,0]*2-1-y[0]))<.001
   pics=[]
   for s in [0,1]:
    for t in (8,24,39,51):
     a=cv2.resize(rgb[s,t],(100,172))[:,:,::-1].copy()
     cv2.putText(a,f'{i} {25*y[s,t*4]:+.1f}',(2,14),0,.38,(20,255,255),1,cv2.LINE_AA)
     pics.append(a)
   rows.append(np.hstack(pics))
  cv2.imwrite(str(out/'audit.jpg'),np.vstack(rows))
 finally:ren.close()

@torch.inference_mode()
def encode(e,rgb):
 x=torch.as_tensor(rgb,device='cuda').float()/255
 x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=torch.cat([pool(e(u).reshape(-1,30,336,768).half()) for u in x.split(1)])
 assert torch.isfinite(z).all()
 return z.cpu().numpy()

def save(file,x,y,yaw,body,crop):
 tmp=file.with_suffix('.tmp.npz')
 np.savez(tmp,x=x,y=y,yaw=yaw,body=body,crop=crop)
 tmp.replace(file)

def build():
 torch.set_num_threads(3);cv2.setNumThreads(1)
 jobs=[(i,False,cache/f'p{i}.npz') for i in order+test_order]+[(i,True,cache/f's{i}.npz') for i in test_order]
 jobs=[j for j in jobs if not j[2].is_file()]
 if not jobs:return
 assert shutil.disk_usage(cache).free>len(jobs)*8_000_000+3_000_000_000
 e=encoder()
 start=time.perf_counter()
 with ThreadPoolExecutor(1) as compute,ThreadPoolExecutor(1) as writer:
  ren=Selected(indoor=True)
  prior=None;write=None
  try:
   for j,(i,seen,file) in enumerate(jobs):
    rgb,*meta=pair(ren,i,seen)
    if prior:
     features=prior.result()
     if write:write.result()
     write=writer.submit(save,prev,features,*labels)
    prior=compute.submit(encode,e,rgb)
    prev,labels=file,meta
    if j%10==0 or j==448:
     print(j,len(jobs),i,round(time.perf_counter()-start,1),flush=True)
   if write:write.result()
   save(prev,prior.result(),*labels)
  finally:ren.close()
 print('complete',len(jobs),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
 if '--audit' in sys.argv:audit()
 else:build()
