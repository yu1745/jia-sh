from action_cache_paths import action_cache
from temporal_data import prep,encoder,torch,np
from natural import sample,Renderer,g,cv2,cache
from rig import align,unit
from scipy.spatial.transform import Rotation
import sys
dest=g.out.parent/'occlusion'
store=action_cache('occlusion')
for path in [dest,store]:path.mkdir(exist_ok=True)
styles=['low','cross','single','waist','fold','raise','sweep','relax']
def check_scene(rgb,frame_count=240):
 # Reject flat canvases and letterboxing. Ignore locally flat walls and floors.
 if rgb.shape!=(frame_count,384,224,3):raise ValueError('Invalid scene shape')
 for band in (rgb[:,:24],rgb[:,-24:],rgb[:,:,:16],rgb[:,:,-16:]):
  if (np.ptp(band[:,::4,::4],axis=(1,2)).max(1)==0).mean()>.9:
   raise ValueError('Flat padding detected')
def arms(a,r,i):
 rng=np.random.default_rng(6001+i)
 modes=[]
 for j in range(0,12,2):
  name=styles[(i*3+j//2)%len(styles)]
  modes.extend([name]*2)
  phase=rng.uniform(-np.pi,np.pi)
  wave=np.sin(np.linspace(0,2*np.pi,20)+phase)
  for s,k in [(1,37),(-1,64)]:
   mode='relax' if name=='single' and s==(-1)**i else name
   u,v={
    'low':([.03,-1,.29],[-.57,-1,.44]),
    'cross':([.01,-1,.48],[-1,-.82,.67]),
    'single':([.07,-1,.58],[-.95,-.85,.93]),
    'waist':([.68,-1,-.05],[-.83,-.75,.65]),
    'fold':([.1,-1,.75],[-1,.35,.32]),
    'raise':([.82,.8,.31],[-.84,.77,-.32]),
    'sweep':([.18,-1,.58],[-.86,-.82,.66]),
    'relax':([.29,-1,.04],[-.09,-1,.24])}[mode]
   u=np.tile(np.array(u,float),(20,1));v=np.tile(np.array(v,float),(20,1))
   u[:,0]+=.035*wave+rng.uniform(-.04,.04)
   if mode in ['fold','cross']:v[:,2]+=.21*s
   if mode=='low':v[:,2]+=.085*s
   if mode=='sweep':
    u[:,0]+=.26*s*wave;v[:,0]+=.6*s*wave;v[:,1]+=.37*wave
   if mode=='raise':u[:,1]+=.38*wave
   u[:,0]*=s;v[:,0]*=s
   rest=np.array([s*.814,-.581,0])
   arm=align(rest,u)
   elbow=align(u,v)@arm
   for idx,rot in [(k,arm),(k+4,arm.transpose(0,2,1)@elbow),(k+8,align(rest,rest+.11*np.stack([wave,wave*0,wave],1)))]:
    a[j:j+2,:,idx:idx+4]=Rotation.from_matrix(rot).as_quat()*[-1,-1,1,1]
 return modes
def crop(rgb,i):
 rng=np.random.default_rng(32513+i)
 frames=[];bottoms=[]
 for pair in range(6):
  bottom=int([360,310,274,248,227,215][(pair+i//6+i)%6]+rng.integers(-7,8))
  top=int(rng.integers(30,48)) if bottom<250 else int(rng.integers(10,31))
  w=round((bottom-top)*224/384)
  left=(224-w)//2+int(rng.integers(-6,7))
  for f in rgb[40*pair:40*pair+40]:
   frames.append(cv2.resize(f[top:bottom,left:left+w],(224,384)))
  bottoms.extend([bottom]*2)
 return np.stack(frames),bottoms
def views(ren,i):
 tags=[]
 rgb,w,f,_=sample(ren,i,primary=True)
 alt,v,h,_=sample(ren,i,edit=lambda a,r:tags.extend(arms(a,r,i)),primary=True)
 assert np.allclose(f,h,atol=1e-4) and np.allclose(w[:,[0,1,3]],v[:,[0,1,3]])
 close,b=crop(rgb,i);other,_=crop(alt,i)
 for frames in (rgb,close,alt,other):check_scene(frames)
 return (rgb,close,alt,other),dict(tags=tags,bottom=b,original=w,modified=v,frame=f)
@torch.inference_mode()
def run(audit):
 ren=Renderer(indoor=True)
 if not audit:e=encoder()
 pics=[]
 try:
  for i in ([0,1,2,3,4,5,9,12,19,23,49,54] if audit else [*range(48,56),*range(36)]):
   path=store/f'{i}.npz'
   if not audit and path.exists():continue
   images,meta=views(ren,i)
   if audit:
    row=[]
    for j in range(6):
     t=j*40+30
     pic=cv2.resize(images[3][t],(100,171))[:,:,::-1].copy()
     cv2.putText(pic,str(i)+' '+meta['tags'][2*j],(2,14),0,.41,(20,255,255),1,cv2.LINE_AA)
     row.append(pic)
    pics.append(np.hstack(row))
   else:
    feats=[]
    for rgb in images:
     with torch.autocast('cuda',dtype=torch.bfloat16):
      z=e(prep(rgb)).reshape(12,10,336,768).half()
     assert torch.isfinite(z).all()
     feats.append(z.cpu().numpy())
    np.savez(store/'tmp.npz',z=np.stack(feats),**meta)
    (store/'tmp.npz').replace(path)
    print(i,flush=True)
 finally:ren.close()
 if audit:cv2.imwrite(str(dest/'audit.jpg'),np.hstack([np.vstack(pics[:6]),np.vstack(pics[6:])]))
if __name__=='__main__':run('--audit' in sys.argv)
