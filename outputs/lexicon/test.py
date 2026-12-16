from readout import *
import csv
def segments():
 ids=np.load(P/'test_ids.npy');data=np.load(P/'test.npy')
 clips=[];meta=[]
 for group in np.split(np.arange(len(ids)),np.where((ids[1:,0]!=ids[:-1,0])|(np.diff(ids[:,1])!=120))[0]+1):
  if len(group)<8:continue
  raw=data[group].reshape(-1,63)
  if np.linalg.norm(np.diff(raw[:,51:54],axis=0),axis=-1).max()>.15:continue
  starts=np.unique(np.r_[np.arange(0,len(raw)-119,56),len(raw)-120])
  clips.append(raw[starts[:,None]+np.arange(120)])
  meta.append((starts,raw[:,51:54],int(ids[group[0],0])))
 return inputs(torch.from_numpy(np.concatenate(clips))),meta
def returned(q,meta):
 offset=0;errs=[];examples=[]
 w=np.sin(np.arange(1,120)*np.pi/120)**2
 for starts,true,i in meta:
  vel=np.zeros_like(true,dtype=float);count=np.zeros((len(true),1))
  for s in starts:
   vel[s+1:s+120]+=w[:,None]*np.diff(q[offset],axis=0)
   count[s+1:s+120]+=w[:,None];offset+=1
  pred=(vel/count.clip(1e-10)).cumsum(0)
  a,b=[v.displacement(p)['position_return'] for p in (true,pred)]
  errs.append(abs(a-b))
  examples.append((i,a,b))
 assert offset==len(q)
 return np.concatenate(errs).mean(0),examples
@torch.inference_mode()
def main():
 x,y=loadsplit('test');ids=np.load(P/'test_ids.npy')[:,0]
 seq,meta=segments()
 print(len(meta),len(set(k for _,_,k in meta)),sum(len(t) for _,t,_ in meta))
 rows=[];stats={};cases={}
 for name in names:
  m=Reader().cuda().eval();m.load_state_dict(torch.load(H/(name+'_head.pt'),weights_only=True))
  s,r=score(m,transform(x,name),y)
  stats[name]=s
  q=torch.cat([m(z)[0] for z in transform(seq,name).split(256)]).cpu().numpy()
  err,examples=returned(q,meta)
  r.update(return_x=err[0],return_y=err[1],return_z=err[2],return_avg=err.mean())
  print(name,*[round(float(a),4) for a in r.values()],flush=True)
  rows.append(dict(name=name,**r))
  if name=='raw':
   z=np.argsort([np.ptp(a[:,2]) for _,a,_ in examples])[len(meta)//2]
   cases['true']=examples[z][1];cases['id']=examples[z][0]
  cases[name]=examples[z][2]
 with (H/'test.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 np.savez(P/'cases.npz',**cases);np.savez(P/'stats.npz',ids=ids,**stats)
 rng=np.random.default_rng(907)
 unique=np.unique(ids);boot=rng.integers(len(unique),size=(5000,len(unique)))
 n=np.array([(ids==k).sum() for k in unique])
 out={}
 for a,b in [('parts','rvq'),('plus','parts'),('refined','parts'),('refined','plus'),('speed','parts'),('cont','raw')]:
  diff=stats[a]-stats[b]
  sums=np.array([diff[ids==k].sum(0) for k in unique])
  sims=sums[boot].sum(1)/n[boot].sum(1,keepdims=True)
  out[a+'-'+b]=dict(zip('rot_deg yaw_deg x_mm y_mm depth_mm norm_mae flip_pct'.split(),np.quantile(sims,[.025,.975],axis=0).T.tolist()))
 (H/'ci95.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
