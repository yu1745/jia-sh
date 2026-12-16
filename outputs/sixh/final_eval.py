"""Run once after freezing the model. Compare paired clips and bootstrap by VMD."""
from predict import *
from stress import challenge
import hashlib,shutil
def ci(old,new,keys):
 rng=np.random.default_rng(9987)
 idx=np.unique(keys)
 diff=new-old
 group=np.array([diff[keys==k].sum(0) for k in idx])
 n=np.array([(keys==k).sum() for k in idx])
 draw=rng.integers(len(idx),size=(10000,len(idx)))
 sims=group[draw].sum(1)/n[draw].sum(1,keepdims=True)
 result={}
 for i,key in enumerate(cols.split()):
  result[key]=dict(delta=float(diff[:,i].mean()),ci95=np.quantile(sims[:,i],[.025,.975]).tolist(),better=int((group[:,i]<0).sum()),n=len(idx))
 return result
def main(name):
 torch.set_num_threads(3)
 source=H/(name+'.pt')
 raw=source.read_bytes()
 digest=hashlib.sha256(raw).hexdigest()
 lock=H/'selected.json'
 meta=dict(name=name,sha256=digest,step=torch.load(source,map_location='cpu',weights_only=True)['step'])
 if lock.exists():assert json.loads(lock.read_text())==meta
 else:atomic(lock,meta)
 (H/'best.pt').write_bytes(raw)
 teacher=teacher_init()
 models=dict(old=restore(H.parent/'scale10k/m26.pt'),new=restore(H/'best.pt'))
 report=dict(selected=meta,results={},intervals={})
 for role,count in [('dev',3),('test',4)]:
  data=dataset(role,count)
  for variant in ['clean','light','soft','framing']:
   ds=data if variant=='clean' else challenge(data,variant)
   results={}
   for run,m in models.items():
    for mode in (['single','mirror'] if variant=='clean' else ['single']):
     key=run+'_'+mode
     met,s,ids=evaluate(Ensemble(m,teacher,mode),ds,teacher)
     print(role,variant,key,len(ids),len(set(ids)),*[round(met[k],5) for k in ['loss','joint_mm','depth_mm','xyz_mm']],flush=True)
     report['results'].setdefault(role,{}).setdefault(variant,{})[key]=met
     results[key]=s
     if variant=='clean':
      np.savez_compressed(H/f'{role}_{key}.npz',metrics=s[:,:9],ids=ids,columns=cols.split())
   if variant=='clean':
    ids=np.array(ids)
    report['intervals'][role]=ci(results['old_single'],results['new_single'],ids)
    report[role+'_n']=dict(windows=len(ids),motions=len(set(ids)))
    big=results['old_single'][:,8]>.20*1000
    report[role+'_large']=dict(windows=int(big.sum()),**{k:float(v[big,4].mean()) for k,v in results.items()})
   del ds
  del data
  atomic(H/'results.json',report)
 val,test=base.validation(teacher)
 report['legacy']={}
 for run,m in models.items():
  values={}
  for k,ds in [('dev11',val),('test12_15',test)]:values[k]=dict(zip(cols.split(),base.evaluate(m,*ds,teacher)))
  report['legacy'][run]=values
 atomic(H/'results.json',report)
 print('legacy',report['legacy'],flush=True)
 # Verify the exported inference API on a portrait RGB clip.
 packed_rgb=np.load(shard('dev',0).with_suffix('.npy'),mmap_mode='c')[0]
 rgb=torch.from_numpy(packed_rgb).reshape(25,192,112,4,3).permute(0,3,1,2,4).reshape(1,100,192,112,3)[:,:,:,2:-2,:]
 pred=predict_rgb(models['new'],teacher,rgb)
 assert pred['tokens'].shape==(1,25,96) and pred['velocity'].shape==(1,25,12)
 assert all(torch.isfinite(v).all() for v in pred.values()) and not pred['center_displacement'][:,0].any()
 print('inference OK',meta)
if __name__=='__main__':main(sys.argv[1])
