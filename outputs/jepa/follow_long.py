from follow_cache import *
def long_plan():
 cs=[]
 for c in plan()['full']:
  k=c['id'];xyz=np.memmap(W/f'sixh/motion/{k}.bin','f',mode='r').reshape(-1,17,3)
  if len(xyz)<480:continue
  start=int(np.clip(c['start']-120,0,len(xyz)-480));a=xyz[start:start+480]
  delta=a[:,11:13].mean((0,1));delta[1]=0
  co,si=np.cos(c['theta']),np.sin(c['theta'])
  j=(a-delta)@np.array([[co,0,-si],[0,1,0],[si,0,co]])
  d=max(c['distance'],1.5-j[:,:,2].min());dep=j[:,:,2]+d
  offset=(j[:,:,0].min()+j[:,:,0].max())*.5
  span=max(c['span'],2.18*d*((abs(j[:,:,0]-offset)+.16)/dep).max()*16/9,2.18*d*((abs(j[:,:,1]-c['aim'])+.19)/dep).max())
  cs.append(dict(c,start=start,distance=float(d),offset=float(offset),delta=delta.tolist(),span=float(span),fov=float(np.rad2deg(2*np.arctan(span/(2*d))))))
 return cs
def ground(c):
 a=truth(c);b=truth(dict(c,start=c['start']+240))
 mid=truth(dict(c,start=c['start']+120))
 b[:,:3]+=mid[120,:3]+a[120,:3]
 full=np.concatenate([a,b])
 assert np.allclose(full[120:360,:3]-a[120,:3],mid[:,:3],atol=1e-5)
 return full
def draw(cs):
 jobs=[dict(c,start=c['start']+t) for c in cs for t in (0,240)]
 def save(i,x):
  np.save(T/f'long{i}.npy',x)
  if i%20==0:print('render',i,flush=True)
 print(render(jobs,save))
@torch.inference_mode()
def run():
 cs=long_plan()
 (E/'long_plan.json').write_text(json.dumps(cs,indent=2))
 starts=np.arange(0,241,6)
 sel=np.sort(np.random.default_rng(77).choice(len(cs),8,replace=False))
 np.savez(E/'long_gt.npz',ids=[c['id'] for c in cs],sel=sel,gt=np.stack([ground(c) for c in cs]),starts=starts)
 if not all((T/f'long{i}.npy').exists() for i in range(len(cs)*2)):draw(cs)
 def clip(i):
  return np.concatenate([np.load(T/f'long{i*2+j}.npy') for j in (0,1)])
 if not (E/'long_resnet.npy').exists():
  net=resnet();buf=[]
  for i,c in enumerate(cs):
   x=clip(i)
   small=F.avg_pool2d(torch.from_numpy(x).cuda().permute(0,3,1,2).float(),2).round().byte()
   z=torch.cat([encode(net,torch.stack([small[s:s+240].reshape(60,4,3,192,112).permute(0,3,4,1,2).reshape(60,192,112,12) for s in starts[j:j+4]])) for j in range(0,len(starts),4)])
   buf.append(z.cpu().numpy())
   if i%10==0:print('long R',i,flush=True)
  np.save(E/'long_resnet.npy',np.stack(buf))
  del net,small,z
 torch.cuda.empty_cache()
 pack=models('k6_space');buf=[]
 for i in sel:
  x=clip(i)
  a=np.stack([one(pack,x[s:s+240])[2] for s in starts])
  buf.append(a);print('long V',i,flush=True)
 np.save(E/'long_k6_space.npy',np.stack(buf))
if __name__=='__main__':run()
