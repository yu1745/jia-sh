"""One continuous 8 s render. Compare local and globally attended sequences."""
from action_cache_paths import action_cache
from temporal_data import encoder,model,torch,np,g
from natural import Renderer,sample,cv2
from occlusion_data import check_scene
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import time,sys
dest=g.out.parent/'context8'
store=action_cache('context8')
for p in (dest,store):p.mkdir(exist_ok=True)
def render(ren,i):
 rng=np.random.default_rng(116000+i)
 rates=rng.permutation([16,30,48,72])
 periods=np.roll(rates,i%4)
 # Each action has its own cadence, phase and start/stop times.
 t=np.arange(240)
 amp=np.zeros((240,4))
 for j in range(4):
  offset=int(rng.integers(-15,16))
  cuts=np.clip(np.array([0,60+offset,120-offset,180+offset,240]),0,240)
  levels=rng.uniform(.48,.98,4)
  levels[rng.choice(4,2,replace=False)]=0
  amp[:,j]=gaussian_filter1d(np.repeat(levels,np.diff(cuts)),5)
 phase=rng.uniform(0,2*np.pi,4)
 wave=np.cos(t[:,None]*2*np.pi/periods+phase)
 hip,squat,arm,bend=(amp*wave).T
 squat=(squat+amp[:,1])*.5
 bend=(bend+amp[:,3])*.5
 def edit(a,r):
  a=a.reshape(240,87)
  a[:]=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0]
  def rot(k,axis,d):a[:,k:k+4]=Rotation.from_euler(axis,d[:,None],degrees=True).as_quat()*[-1,-1,1,1]
  rot(13,'y',hip*40);rot(17,'x',bend*41)
  a[:,11]=-(.014+.33*squat)/.105
  for s,k,col in [(1,37,53),(-1,64,80)]:
   a[:,col]=s*.125/.105
   rot(k,'z',s*(-16+18*amp[:,2])+arm*36)
   rot(k+4,'y',-s*(19+8*np.sin(t*.09)))
 rgb,_,f,_=sample(ren,i,edit=edit,primary=True)
 # Derive posture labels from actual post-IK geometry, motion amplitudes from controls.
 f=f.reshape(240,-1)
 target=np.stack([amp[:,0],np.clip((f[:,1]-.14)/.86,0,1),amp[:,2],f[:,3]],1)
 if i%4 in (1,2):
  b=int(rng.integers(224,304));w=round((b-30)*224/384)
  rgb=np.stack([cv2.resize(x[30:b,112-w//2:112-w//2+w],(224,384)) for x in rgb])
 check_scene(rgb)
 return rgb,target,periods
def features(e,q,rgb,stride,group):
 a=torch.as_tensor(rgb[::stride].copy(),device='cuda').float()/255
 a=(a-a.new_tensor([.485,.456,.406]))/a.new_tensor([.229,.224,.225])
 a=a.reshape(-1,group,384,224,3).permute(0,4,1,2,3).contiguous().bfloat16()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=e(a).reshape(-1,336,768)
  assert len(z)==120//stride
  f=q.proj(q.norm(z))+q.space
  u=q.read(q.q.expand(len(f),-1,-1),f,f,need_weights=False)[0]
 assert torch.isfinite(u).all()
 return u.float().cpu().numpy()
@torch.inference_mode()
def run():
 ren=Renderer(indoor=True)
 if '--audit' in sys.argv:
  rows=[]
  for i in [0,1,2,3,7,10,48,49]:
   rgb,y,p=render(ren,i)
   rows.append(np.hstack([cv2.resize(rgb[t],(94,161)) for t in range(10,240,30)]))
  cv2.imwrite(str(dest/'audit.jpg'),np.vstack(rows)[:,:,::-1])
  ren.close();return
 e=encoder();q=model(11).cuda().eval()
 for i in [*range(48,72),*range(48)]:
  path=store/f'{i}.npz'
  if path.exists():continue
  rgb,y,p=render(ren,i)
  record=dict(y=y,period=p)
  for key,s,n in [('short',1,20),('local',2,20),('global2',2,120)]:
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
   record[key]=features(e,q,rgb,s,n)
   record[key+'_ms']=(time.perf_counter()-start)*1000
   record[key+'_mem']=torch.cuda.max_memory_allocated()/2**20
  np.savez(store/'tmp.npz',**record);(store/'tmp.npz').replace(path)
  if i%5==0:print(i,record['global2_ms'],flush=True)
 ren.close()
if __name__=='__main__':run()
