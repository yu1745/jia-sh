from knee_features import np,src,seeds
import json
folder=src.parent/'roll'
runs=[np.load(folder/f'test{s}.npz') for s in seeds]
y=runs[0]['y']
assert all(np.array_equal(r['y'],y) for r in runs)
def metrics(y,p):
 t=y[:,:4]>=.25;v=p[:,:4]>=.25
 tp=(t&v).sum(0)
 ratio=lambda n,d:n/d.clip(1)
 return np.stack([ratio(tp,t.sum(0)),ratio(tp,v.sum(0)),ratio(2*tp,t.sum(0)+v.sum(0)),ratio((v&~t).sum(0),(~t).sum(0)),abs(y[:,:4]-p[:,:4]).mean(0)],1)
def roll(y,p):
 t=(y[:,4]-.5)*50;v=(p[:,4]-.5)*50
 active=abs(t)>=5
 return dict(mae=float(abs(t-v).mean()),zero=float(abs(t).mean()),direction=float((t[active]*v[active]>0).mean()) if active.any() else None,n=int(active.sum()),std=float(v.std()))
out={'columns':['recall','precision','f1','fpr','mae'],'rows':['hip','squat','arm','bend']}
a,b=[np.mean([r[k] for r in runs],0) for k in 'AB']
for key,idx in [('original',slice(1,384,2)),('natural',slice(384,576)),('roll',slice(576,None)),('all',slice(None))]:
 print(key)
 row=out[key]={}
 for k,p in [('A',a),('B',b)]:
  scores=metrics(y[idx],p[idx]);row[k]=scores.tolist()
  print(k,scores.round(4),'macro F1',scores[:,2].mean().round(4))
 row['angle']=roll(y[idx],b[idx]);print(row['angle'])
row=out['all']
row['seed_delta']=[((metrics(y,r['B'])-metrics(y,r['A']))[:,2]*100).tolist() for r in runs]
print('F1 delta',np.round(row['seed_delta'],2))
rng=np.random.default_rng(42)
# Resample whole 12-clip camera blocks, keeping both framings of each natural block together.
def sample():
 groups=[np.arange(384).reshape(-1,12),np.arange(384,576).reshape(-1,24),np.arange(576,768).reshape(-1,12)]
 return np.concatenate([g[rng.integers(len(g),size=len(g))].ravel() for g in groups])
delta=[]
for _ in range(2500):
 ix=sample()
 scores=(metrics(y[ix],b[ix])-metrics(y[ix],a[ix]))[:,2]*100
 delta.append([*scores,scores.mean()])
row['F1_delta_interval_pp']=np.percentile(delta,[2.5,97.5],axis=0).tolist()
print('interval',np.round(row['F1_delta_interval_pp'],2))
(folder/'metrics.json').write_text(json.dumps(out,indent=2))
