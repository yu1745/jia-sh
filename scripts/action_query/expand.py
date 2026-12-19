from action_cache_paths import action_cache
import generate as g
import numpy as np,itertools,json
cache=action_cache('v2_native');out=g.out.parent/'v2'
for p in (out,cache):p.mkdir(exist_ok=True,parents=True)
base=960;train_end=2880;dev_end=3072;half=384
def plan():
 rng=np.random.default_rng(12873)
 rows=g.plan()[:base]
 assert rows==json.loads((g.out/'plan.json').read_text())[:base]
 people=['01','03','05','07','08','09']
 dev=[(0,1,2),(2,3,4)]
 test=[c for c in itertools.combinations(range(5),3) if c not in dev]
 for split,size in [('train',960),('dev',96),('test',192)]:
  for n in range(size):
   if n%6==0:
    body=str(rng.choice(people))
    angle=float(rng.uniform(-np.pi,np.pi))
    style=dict(distance=float(rng.uniform(3.42,3.8)),offset=float(rng.uniform(-.05,.05)),height=float(rng.uniform(.8,1.15)),black=bool(rng.random()<.2),pants=0.,sleeve=0.)
   if split=='train':
    axis=n%5
    others=rng.choice([j for j in range(5) if j!=axis],int(n%4!=0),replace=False)
   else:
    combos=dev if split=='dev' else test
    triple=combos[n%len(combos)]
    axis=triple[(n//len(combos))%3]
    others=[j for j in triple if j!=axis]
   y=np.zeros(5);y[others]=rng.uniform(.32,1,len(others))
   cfg=dict(split=split,axis=axis,body=body,theta=angle,style=style,phase=rng.uniform(-np.pi,np.pi,5).tolist(),period=rng.integers(11,21,5).tolist())
   rows.append(dict(cfg,y=y.tolist()))
   y[axis]=rng.uniform(.32,1)
   rows.append(dict(cfg,y=y.tolist()))
 for i,r in enumerate(rows[dev_end:]):
  rows.append(dict(r,body=['02','04'][(i//12)%2],split='new'))
 assert len(rows)==dev_end+2*half
 for l,r in zip(rows[::2],rows[1::2]):
  assert dict(l,y=r['y'])==r
  assert list(np.flatnonzero(np.subtract(r['y'],l['y'])))==[l['axis']]
 def patterns(a):return {tuple(np.flatnonzero(x['y'])) for x in a}
 assert patterns(rows[train_end+1:dev_end:2])==set(dev)
 assert patterns(rows[dev_end+1::2])==set(test)
 assert max(map(len,patterns(rows[:train_end])))==2
 assert all(j['body'] in people for j in rows[:dev_end+half])
 return rows
if __name__=='__main__':g.run(plan(),cache,out,base//12)
