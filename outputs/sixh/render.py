from pathlib import Path
import numpy as np,sys,json,shutil,os,base64,time
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'sixh';D=P/'motion'
sys.path.insert(0,str(H.parent/'spatial26'))
import stream
def payload(i,c):
 with open(D/f"{c['id']}.raw",'rb') as f:
  f.seek(c['start']*348)
  a=np.frombuffer(f.read(34800),np.float32).reshape(100,87).copy()
 for k in [10,53,80]:a[:,k:k+3]-=np.array(c['delta'])/.105
 bg=(W/f"rgb/portrait{c['bgseed']}_bg.png").read_bytes()
 return json.dumps([i,c,base64.b64encode(bg).decode(),base64.b64encode(a).decode()]).encode()
stream.payload=payload
def plan(role,n,folder):
 if (folder/'plan.json').exists():return json.loads((folder/'plan.json').read_text())
 rng=np.random.default_rng(dict(dev=382,test=483,train=855,extra=918)[role])
 configs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())
 configs=configs[:24] if role=='dev' else configs[24:48] if role=='test' else configs[48:]
 rows=json.loads((H/'sources.json').read_text())
 selected=[r['id'] for r in rows if r['role']==('train' if role=='extra' else role)]
 if role=='extra':selected=[k for k in selected if k>=10510]
 rigs={};bank={}
 for k in selected:
  a=np.memmap(D/f'{k}.bin','f',mode='r').reshape(-1,17,3)
  root=np.memmap(D/f'{k}.raw','f',mode='r').reshape(-1,87)
  windows=[]
  for start in range(0,len(a)-99,30):
   b=root[start:start+100]
   if np.linalg.norm(np.diff(b[:,10:13],axis=0),axis=1).max()>1.4 or abs(b[:,11]).max()>7:continue
   if b[:,[37,38,39,64,65,66]].std(0).max()<.035:continue
   if max(np.linalg.norm(b[:,q:q+3]-b[:,10:13],axis=1).max() for q in [53,80])>17:continue
   windows.append(start)
  if windows:rigs[k]=a;bank[k]=windows;rng.shuffle(windows)
 print(role,len(bank),sum(map(len,bank.values())),flush=True)
 alljobs=[];ids=list(bank)
 for epoch in range(1000):
  rng.shuffle(ids)
  for k in ids:
   start=bank[k][epoch%len(bank[k])]
   a=rigs[k][start:start+100]
   delta=a[:,11:13].mean((0,1));delta[1]=0
   c=configs[int(rng.integers(len(configs)))].copy()
   c['theta']=float(rng.uniform(-.45,.45))
   c['distance']=float(rng.uniform(2.85,4.6))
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
   c.update(id=k,start=start,delta=delta.tolist(),offset=float(offset),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),span=float(span),bgseed=c['seed'],seed=2000000+len(alljobs))
   alljobs.append(c)
   if len(alljobs)>=n*1.10:break
  if len(alljobs)>=n*1.10:break
 (folder/'plan.json').write_text(json.dumps(alljobs))
 return alljobs
def render(role,n):
 dest=P/role;dest.mkdir(exist_ok=True)
 jobs=plan(role,n,dest)
 count=cursor=0
 while (dest/f's{count//100:03}.json').exists():
  cursor=json.loads((dest/f's{count//100:03}.json').read_text())['cursor'];count+=100
 while count<n:
  if shutil.disk_usage(P).free<32*1024**3:raise RuntimeError('disk reserve')
  pending={};group=[];out=None;start=cursor
  def store(i,frame):
   nonlocal count,cursor,group,out
   if count>=n:return
   pending[start+i]=frame
   if len(pending)>50:raise RuntimeError('worker stalled')
   while cursor in pending and count<n:
    a=pending.pop(cursor);c=jobs[cursor];cursor+=1
    if a is None:continue
    if not group:out=np.lib.format.open_memmap(dest/'pending.npy',mode='w+',dtype='uint8',shape=(100,*a.shape))
    out[len(group)]=a;group.append(c)
    if len(group)==100:
     name=f's{count//100:03}'
     out.flush();out=None
     os.replace(dest/'pending.npy',dest/(name+'.npy'))
     (dest/'pending.tmp').write_text(json.dumps(dict(cursor=cursor,jobs=group)))
     os.replace(dest/'pending.tmp',dest/(name+'.json'))
     count+=100;group=[]
     print(time.strftime('%H:%M:%S'),role,count,cursor,flush=True)
  end=min(len(jobs),start+min(2100,n-count+max(8,int(.016*(n-count)))))
  assert end>start
  stream.render(jobs[start:end],store,2)
  if count<n and group:cursor=json.loads((dest/f's{count//100-1:03}.json').read_text())['cursor'] if count else 0
if __name__=='__main__':
 for arg in sys.argv[1:]:
  role,n=arg.split('=');render(role,int(n))
