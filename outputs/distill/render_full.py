from distill import *
import importlib.util
def prepare():
 spec=importlib.util.spec_from_file_location('sixrender',H/'render.py')
 r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
 exclude=json.loads((H/'exclude.json').read_text())['test']
 cs={}
 for i in range(4):
  for c in manifest(shard('test',i)):
   k=c['id']
   if k in cs or k in exclude:continue
   first=c['start']-68;a=rig(k)[first:first+240]
   if first<0 or len(a)<240:continue
   if np.linalg.norm(np.diff(a[:,11:13].mean(1),axis=0),axis=-1).max()>.22:continue
   delta=a[:,11:13].mean((0,1));delta[1]=0
   j=(a-delta)@camera(c).T
   d=4.;z=j[:,:,2]+d
   offset=(j[:,:,0].min()+j[:,:,0].max())*.5
   aim=.95
   if z.min()<1:continue
   span=max(2.15,2.25*d*((abs(j[:,:,0]-offset)+.18)/z).max()*16/9,2.25*d*((abs(j[:,:,1]-aim)+.19)/z).max())
   if span>5.5:continue
   cs[k]=dict(c,start=first,height=aim,aim=aim,distance=d,offset=float(offset),delta=delta.tolist(),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))))
 jobs=[dict(c,start=c['start']+s,seed=9000000+3*i+j) for i,c in enumerate(cs.values()) for j,s in enumerate([0,72,140])]
 print('candidates',len(cs),flush=True)
 bank={}
 def save(i,x):
  if x is not None:bank[i]=x
 print(r.stream.render(jobs,save,1),flush=True)
 folder=W/'distill'/'full';folder.mkdir(exist_ok=True)
 kept=[];dif=[]
 for i,c in enumerate(cs.values()):
  if not all(3*i+q in bank for q in range(3)):continue
  x,y,z=[bank[3*i+q] for q in range(3)]
  dif.append(max(np.abs(x[18:].astype(float)-y[:7]).mean(),np.abs(y[17:].astype(float)-z[:8]).mean()))
  np.save(folder/f"{c['id']}.npy",np.concatenate([x,y[7:],z[8:]]))
  kept.append(c)
 print('kept',len(kept),'overlap mean/max',np.mean(dif),np.max(dif))
 (R/'full.json').write_text(json.dumps(kept,indent=2))
if __name__=='__main__':prepare()
