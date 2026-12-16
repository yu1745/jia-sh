from train_stride import *
def restore_head(name):
 ck=torch.load(A/(name+'.pt'),map_location='cpu',weights_only=True)
 m=Readout(ck['mode']);m.load_state_dict(ck['state'])
 return m.cuda().to(memory_format=torch.channels_last).eval(),ck['k'],ck['step']
@torch.no_grad()
def evaluate():
 d=json.loads((A/'selection.json').read_text())
 jobs=plan()['full']
 a=np.load(W/'axes32/rgb.npz')
 assert np.array_equal(a['test_ids'],[c['id'] for c in jobs])
 y=torch.from_numpy(a['test']).cuda();gold=load('gold')[0].view(65,60,32)
 ids=a['test_ids'];small=np.ptp(a['test'][:,:,2],axis=1)<.30
 assert small.sum()==24
 report={};raw={};tags=['full','full02','full04']
 for name in d['quality']:
  m,k,step=restore_head(name)
  assert quality(torch.load(A/(name+'.pt'),map_location='cpu',weights_only=True)['dev'])==d['quality'][name]
  vals={}
  for i,key0 in enumerate(tags):
   x=arrays(range(42+65*i,107+65*i),k,m.detail)
   vals[key0]=check(m,x,y,gold)
  raw[name]=vals
  print(name,step,np.mean(list(vals.values()),axis=(0,1)).round(4),flush=True)
 prior=np.load(R/'vectors.npz')['high'].reshape(3,65,60,32)
 original=head('joint/e2e').eval()
 base=np.load(D/'predictions.npz')
 m=restore_head('k1_mean')[0]
 ck=torch.load(R/'best.pt',map_location='cpu',weights_only=True)
 m.decoder.load_state_dict(ck['decoder'])
 for name,h in [('resnet',original),('previous',m.decoder)]:
  raw[name]={}
  for i,tag in enumerate(tags):
   z=torch.from_numpy(base[tag] if name=='resnet' else prior[i]).cuda().reshape(65,60,32).half().float()
   p,r=h.eval()(z)
   raw[name][tag]=metrics((z,p,r),y[:,:,:3],y[:,:,3:].unflatten(-1,(3,3)),gold).cpu().numpy()
 ref=json.loads((R/'results.json').read_text())
 with (A/'details.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['name','domain','id',*cols])
  for name,sc in raw.items():
   sc['video']=np.mean([sc[k] for k in tags],axis=0)
   sc['unseen']=(sc['full02']+sc['full04'])/2
   report[name]={}
   for k,x in sc.items():
    assert np.isfinite(x).all()
    report[name][k]=dict(zip(cols,x.astype(float).mean(0)))
    for i,rec in enumerate(x):w.writerow([name,k,ids[i],*rec])
   for mask,t in [(small,'small'),(~small,'large')]:
    report[name][t]=dict(zip(cols,sc['video'][mask].astype(float).mean(0)))
 for name,baseline in [('resnet','resnet'),('previous','high')]:
  for key0 in keys:assert abs(report[name]['video'][key0]-ref[baseline]['video'][key0])<.01
 k=d['stride'];mode=d['mode'];best=d['best']
 pairs=[(best,refname) for refname in ['resnet','previous','k1_mean']]+[(f'k{j}_mean','k1_mean') for j in [3,6]]+[(f'k{k}_space',f'k{k}_mean'),(f'k{k}_space_time',f'k{k}_space'),(f'k{k}_mean_z',f'k{k}_mean')]
 for name in d['quality']:
  if name.endswith('_z') and 'mean' not in name:pairs.append((name,name.replace('time_z','space_time').replace('space_z','space')))
 draw=np.random.default_rng(42).integers(65,size=(10000,65));diff={}
 for new,old in pairs:
  delta=raw[new]['video']-raw[old]['video']
  ci=np.quantile(delta[draw].mean(1),[.025,.975],axis=0)
  diff[new+'-'+old]={key0:dict(delta=float(a),ci95=b.tolist(),lower=int((delta[:,i]<0).sum())) for i,(key0,a,b) in enumerate(zip(cols,delta.mean(0),ci.T))}
 (A/'results.json').write_text(json.dumps(dict(metrics=report,changes=diff),indent=2))
if __name__=='__main__':evaluate()
