from pathlib import Path
import sys,json,numpy as np,inspect,time
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'pure'))
import render8 as r
D=r.W/'axes32/extra';D.mkdir(exist_ok=True)
def plan():
 a=np.load(D.parent/'rgb.npz')
 tr=set(a['train_ids'][~a['dev']])
 old={c['id']:c for c in json.loads((r.R/'plan.json').read_text()) if c['id'] in tr}
 src=inspect.getsource(r.jobs).replace('814','12792').replace("if r['role']=='train'","if r['id'] in old").replace('a=z[start:start+240]',"if abs(start-old[k]['start'])<240:continue\n   a=z[start:start+240]").replace('5400000','7700000').replace('-.4,.4','-.55,.55')
 env=dict(vars(r),old=old)
 exec(src,env)
 cs=env['jobs']()
 for c in list(old.values())[:240]:
  k=c['id'];i=len(cs);wear=['01','07','08'][(i+1)%3]
  if wear==c['wear']:wear=['01','07','08'][(i+2)%3]
  b=cs[i%350]
  a=np.memmap(r.W/f'sixh/motion/{k}.bin','f',mode='r').reshape(-1,17,3)[c['start']:c['start']+240]
  theta=c['theta']+(.32 if c['theta']<0 else -.32)
  co,si=np.cos(theta),np.sin(theta)
  j=(a-c['delta'])@np.array([[co,0,-si],[0,1,0],[si,0,co]])
  d=c['distance'];dep=j[:,:,2]+d;aim=c['aim'];off=(j[:,:,0].min()+j[:,:,0].max())*.5
  if dep.min()<1:continue
  span=max(2.15,2.18*d*((abs(j[:,:,0]-off)+.16)/dep).max()*16/9,2.18*d*((abs(j[:,:,1]-aim)+.19)/dep).max())
  if span>4.5:continue
  cs.append(dict(c,wear=wear,actual=wear,seed=7700000+i,index=i,theta=theta,offset=float(off),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),bgseed=b['bgseed'],sleeve=b['sleeve'],pants=b['pants'],tint=b['tint']))
 assert all(c['id'] in tr and c['cut'] is None for c in cs)
 return cs
if __name__=='__main__':
 cs=plan();(H/'extra.json').write_text(json.dumps(cs))
 print(len(cs),flush=True);start=time.time()
 for r.new in [False,True]:
  group=[c for c in cs if (c['wear']!=c['actual'])==r.new and not (D/f"{c['index']}.npy").exists()]
  def save(i,x):
   if x is None:return
   k=group[i]['index']
   np.save(D/f'{k}.tmp.npy',x)
   (D/f'{k}.tmp.npy').replace(D/f'{k}.npy')
   if i%50==0:print(i,time.time()-start,flush=True)
  if group:print(r.env['render'](group,save,2),flush=True)
 print('done',len(list(D.glob('*.npy'))))
