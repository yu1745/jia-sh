"""Validate actual post-IK targets, splits and clip metadata before publication."""
from action_cache_paths import action_cache
from pathlib import Path
import numpy as np, json,hashlib
root=Path(__file__).resolve().parents[2]
src=action_cache('roll_scale');out=root/'artifacts/action_query/roll_scale'
manifest=json.loads((out/'manifest.json').read_text())
train=[f'base{i}' for i in range(112)]
val=[f'base{i}' for i in range(112,128)]
oldtest=[f'base{i}' for i in range(128,144)]
new=[f"p{r['i']}" for r in manifest[:1008]]
newtest=[f'p{i}' for i in range(1008,1056)]
known=[f's{i}' for i in range(1008,1056)]
def load(name):
 with np.load(src/(name+'.npz')) as a:
  body,y,v,c=(a[k] for k in ('body','y','yaw','crop'))
  assert body[0]==body[1] and c[0]==c[1]
  assert y.shape==v.shape==(2,240) and abs(y[0]+y[1]).max()<.001
  assert abs(y).max()<=1 and v.min()>=0 and v.max()<=180
  if name.startswith('p'):
   i=int(name[1:]);m=byid[i]
   assert body[0]==m['body'] and bool(c[0])==(m['bottom']<384)
   assert abs(abs(y).max()*25-m['peak'])<.1
  return body[0],y[0]*25,v[0],bool(c[0])
byid={m['i']:m for m in manifest}
data={k:load(k) for k in train+val+oldtest+new+newtest+known}
def signature(y):
 a=np.rint(y*100).astype('<i2')
 return min(a.tobytes(),(-a).tobytes())
hashes=[signature(y) for k,(_,y,_,_) in data.items() if not k.startswith('s')]
assert len(hashes)==len(set(hashes)), 'duplicate trajectory'
for k,t in zip(newtest,known):
 np.testing.assert_allclose(data[k][1],data[t][1],atol=.01)
 np.testing.assert_allclose(data[k][2],data[t][2],atol=.01)
 assert data[k][3]==data[t][3]
people=lambda keys:set(str(data[q][0]) for q in keys)
assert not people(train+new)&people(oldtest+newtest)
assert people(known)<=people(train+new)
def stats(keys):
 b,y,v,c=map(np.asarray,zip(*(data[k] for k in keys)))
 return dict(pairs=len(keys),people=sorted(people(keys)),crop=int(c.sum()),low=int((abs(y).max(1)<2.5).sum()),
  neutral_pct=round(float(100*(abs(y)<=1).mean()),2),strong_pct=round(float(100*(abs(y)>=12).mean()),2),
  side_pct=round(float(100*((v>=60)&(v<120)).mean()),2),mean_abs=round(float(abs(y).mean()),3))
result={k:stats(q) for k,q in dict(B=train,C=train+new[:448],D=train+new,validation=val,legacy=oldtest,unseen=newtest,seen=known).items()}
for k,r in result.items():print(k,r)
(out/'quality.json').write_text(json.dumps(result,indent=2))
