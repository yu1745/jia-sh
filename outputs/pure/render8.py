from pathlib import Path
import numpy as np,sys,json,inspect,subprocess,base64
R=Path(__file__).resolve().parent;W=R.parents[1]/'work';Q=W/'pure'
sys.path.insert(0,str(R.parent/'spatial26'))
import stream,renderer
def jobs():
 rng=np.random.default_rng(814)
 configs=json.loads((R.parent/'portrait_gpu/jobs.json').read_text())[48:]
 sources=[r['id'] for r in json.loads((R.parent/'sixh/sources.json').read_text()) if r['role']=='train']
 rng.shuffle(sources);cs=[]
 for k in sources:
  z=np.memmap(W/f'sixh/motion/{k}.bin','f',mode='r').reshape(-1,17,3)
  for start in rng.permutation(np.arange(0,len(z)-239,15))[:80]:
   a=z[start:start+240]
   if np.linalg.norm(np.diff(a[:,11:13].mean(1),axis=0),axis=-1).max()>.22 or a.std(0).max()<.05:continue
   delta=a[:,11:13].mean((0,1));delta[1]=0
   c=configs[rng.integers(len(configs))].copy()
   theta=rng.uniform(-.4,.4);co,si=np.cos(theta),np.sin(theta)
   j=(a-delta)@np.array([[co,0,-si],[0,1,0],[si,0,co]])
   d=rng.uniform(3.1,4.7);dep=j[:,:,2]+d
   offset=(j[:,:,0].min()+j[:,:,0].max())*.5;aim=rng.uniform(.88,1.04)
   if dep.min()<1:continue
   span=max(2.15,2.18*d*((abs(j[:,:,0]-offset)+.16)/dep).max()*16/9,2.18*d*((abs(j[:,:,1]-aim)+.19)/dep).max())
   if span>4.5:continue
   i=len(cs);wear=['01','07','08'][i%3];new=(i//3)%2==0
   actual=dict(zip(['01','07','08'],['03','05','09']))[wear] if new else wear
   c.update(id=k,start=int(start),height=aim,aim=aim,distance=d,offset=float(offset),delta=delta.tolist(),theta=theta,fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),bgseed=c['seed'],seed=5400000+i,wear=wear,actual=actual,index=i,cut=None)
   if new:c.update(sleeve='0',pants='0',black=False)
   cs.append(c);break
 return cs
def build(mode):
 renderer.build(mode)
 js=(renderer.P/'scene.js').read_text(encoding='utf8')
 js=js.replace('L=144,A=256,x=(k%10)*L,y=(9-Math.floor(k/10))*A','L=108,A=192,x=(k%20)*L,y=(11-Math.floor(k/20))*A').replace('L*10','L*20').replace('A*10','A*12').replace('k===99','k===239').replace('1440','2160').replace('2560','2304')
 (renderer.P/'pure.js').write_text(js,encoding='utf8')
 b=(renderer.P/'build.cjs').read_text().replace('scene.js','pure.js').replace('page.html','pure.html')
 if new:b=b.replace("'rocket/'+k+'.glb'","'rocket/'+({'01':'03','07':'05','08':'09'}[k])+'.glb'")
 (renderer.P/'pure.cjs').write_text(b)
 subprocess.run(['node',str(renderer.P/'pure.cjs')],check=True)
def payload(i,c):
 a=np.fromfile(W/f"sixh/motion/{c['id']}.raw",'f',count=240*87,offset=c['start']*348).reshape(240,87)
 for k in [10,53,80]:a[:,k:k+3]-=np.array(c['delta'])/.105
 bg=(W/f"rgb/portrait{c['bgseed']}_bg.png").read_bytes()
 return json.dumps([i,c,base64.b64encode(bg).decode(),base64.b64encode(a).decode()]).encode()
def convert(buf):
 a=np.frombuffer(buf,np.uint8).reshape(2304,2160,4)[::-1,:,:3].reshape(12,192,20,108,3).transpose(0,2,1,3,4).reshape(240,192,108,3)
 border=np.concatenate([a[:,0],a[:,-1],a[:,:,0],a[:,:,-1]],1)
 if np.ptp(border,axis=0).max()>6:return None
 return a
env=dict(vars(stream),build=build,convert=convert,payload=payload,JS=stream.JS.replace('j<100','j<240'))
exec(inspect.getsource(stream.render).replace('1440*2560','2160*2304').replace('page.html','pure.html'),env)
if __name__=='__main__':
 cs=jobs();(R/'plan.json').write_text(json.dumps(cs))
 print(len(cs),flush=True)
 for new in [True,False]:
  group=[c for c in cs if (c['wear']!=c['actual'])==new and not (Q/f"{c['index']}.npy").exists()]
  kept=[]
  def save(i,x):
   if x is None:return
   k=group[i]['index']
   np.save(Q/f'{k}.tmp.npy',x)
   (Q/f'{k}.tmp.npy').replace(Q/f'{k}.npy')
   kept.append(k)
  if group:print(env['render'](group,save,2),len(kept),flush=True)
 print('done',flush=True)
