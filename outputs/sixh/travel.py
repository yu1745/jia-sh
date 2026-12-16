from render import *
def prepare():
 folder=P/'travel';folder.mkdir(exist_ok=True)
 if (folder/'plan.json').exists():return
 rng=np.random.default_rng(9864)
 configs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())[48:]
 selected=[r['id'] for r in json.loads((H/'sources.json').read_text()) if r['role']=='train']
 rigs={};bank={}
 for k in selected:
  a=np.memmap(D/f'{k}.bin','f',mode='r').reshape(-1,17,3)
  root=np.memmap(D/f'{k}.raw','f',mode='r').reshape(-1,87)
  windows=[]
  for start in range(int(rng.integers(8,23)),len(a)-99,30):
   b=root[start:start+100]
   if np.linalg.norm(np.diff(b[:,10:13],axis=0),axis=1).max()>1.4 or abs(b[:,11]).max()>7:continue
   if b[:,[37,38,39,64,65,66]].std(0).max()<.035:continue
   if max(np.linalg.norm(b[:,q:q+3]-b[:,10:13],axis=1).max() for q in [53,80])>17:continue
   windows.append(start)
  if windows:rigs[k]=a;bank[k]=windows;rng.shuffle(windows)
 print('travel',len(bank),sum(map(len,bank.values())),flush=True)
 groups=[[],[],[]];ids=list(bank)
 for epoch in range(160):
  rng.shuffle(ids)
  for k in ids:
   if len(bank[k])<=epoch:continue
   start=bank[k][epoch]
   a=rigs[k][start:start+100]
   delta=a[:,11:13].mean((0,1));delta[1]=0
   c=configs[int(rng.integers(len(configs)))].copy()
   c['theta']=float(rng.uniform(-.72,.72))
   c['distance']=float(rng.uniform(2.65,4.7))
   c['height']=float(rng.uniform(.78,1.35));c['aim']=float(rng.uniform(.89,1.04))
   co,si=np.cos(c['theta']),np.sin(c['theta'])
   d,h=c['distance'],c['height']
   pitch=np.arctan2(c['aim']-h,d)
   x,y,z=((a-delta)@np.array([[co,0,-si],[0,1,0],[si,0,co]])-[0,h,-d]).transpose(2,0,1)
   Z=z*np.cos(pitch)+y*np.sin(pitch)
   if Z.min()<1:continue
   Y=y*np.cos(pitch)-z*np.sin(pitch)
   offset=(x.min()+x.max())*.5
   R=np.array([.16,.13,.13,.11,.14,.1,.1,.085,.085,.155,.155,.13,.13,.105,.105,.14,.14])
   span=max(2.09,2.15*d*((abs(x-offset)+R)/Z).max()*16/9,2.15*d*((abs(Y)+R)/Z).max())
   if not span<4:continue
   zc=z[:,[5,6,11,12]].mean(1)
   amplitude=np.abs(zc-zc[0]).mean()
   c.update(id=k,start=start,delta=delta.tolist(),offset=float(offset),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),span=float(span),bgseed=c['seed'],dz=float(amplitude))
   groups[0 if amplitude<.09 else 1 if amplitude<.24 else 2].append(c)
 print('groups',list(map(len,groups)),flush=True)
 high=groups[2][:6700];mid=groups[1][:13800-len(high)]
 jobs=high+mid+groups[0][:18000-len(high)-len(mid)]
 assert len(jobs)==18000
 rng.shuffle(jobs)
 for i,c in enumerate(jobs):c['seed']=3000000+i
 print('mean',np.mean([c['dz'] for c in jobs]),flush=True)
 (folder/'plan.json').write_text(json.dumps(jobs))
if __name__=='__main__':
 prepare()
 import direct
 direct.main('travel',160)
