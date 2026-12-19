from action_cache_paths import action_cache
from context_data import encoder,torch,np,g,Renderer,sample,check_scene,cv2,Rotation,gaussian_filter1d
from knee_targets import frame_scores
import sys
dest=g.out.parent/'unified8';store=action_cache('unified8')
for p in (dest,store):p.mkdir(exist_ok=True)
tasks=['hold','pulse','turn','step','mixed','mixed','turn','pulse']
def render(ren,i,*,direction_only=False,roll=None):
 r=np.random.default_rng(814031+i)
 # Shuffle arm, camera and crop independently of motion and avatar.
 body=(['01','03','05','07','08','09'][(i+i//8)%6] if i<160 else ['02','04'][(i+i//8)%2])
 kind=tasks[i%8]
 t=np.arange(240)
 def envelope():
  u=r.uniform(.41,1,4);u[r.choice(4,2,replace=False)]=0
  return gaussian_filter1d(np.repeat(u,60),6)
 def wave():return np.cos(t*2*np.pi/r.uniform(15,77)+r.uniform(0,6.28))
 hip,arm=envelope(),envelope()
 bend=envelope()*(1+wave())*.5
 h=hip*wave();a=arm*wave()
 start=r.integers(16,60);end=r.integers(165,226)
 gate=gaussian_filter1d(((t>start)&(t<end)).astype(float),r.uniform(5,12))
 depth=gate*r.uniform(.74,1.)
 turn=np.zeros(240)
 if kind=='mixed':depth=envelope()*(1+wave())*.5
 if kind=='step':depth=.03*(1+wave())
 if kind in ('pulse','turn'):depth*=.81+.19*wave()
 if kind=='turn':turn=gate*r.choice([-1,1])*r.uniform(40,66)*np.tanh((t-120)/36)
 if direction_only:return hip,h,turn,body
 def edit(rows,rig):
  z=rows.reshape(240,87)
  z[:]=g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0]
  def rot(k,axis,d):z[:,k:k+4]=Rotation.from_euler(axis,d[:,None] if d.ndim==1 else d,degrees=True).as_quat()*[-1,-1,1,1]
  rot(13,'y',turn+h*40)
  rot(17,'YX',np.c_[turn,bend*33+depth*9])
  z[:,11]=-(.014+.47*depth)/.105
  spread=r.uniform(.075,.158) if kind!='step' else .025
  flex=r.uniform(12,30)
  for s,k,col in [(1,37,53),(-1,64,80)]:
   rot(k,'z',s*(-20+20*arm)+a*36)
   rot(k+4,'y',-s*(26+10*np.sin(t*.09)))
   rot(col-4,'y',s*flex*(.4+.6*depth))
   foot=rig.orig[('L' if s==1 else 'R')+'Foot']
   # Rotate foot targets around the pivot in small alternating steps.
   theta=turn.copy()
   if kind=='turn':
    start_step=(t//16)*16+(0 if s==1 else 8)
    frac=np.clip((t-start_step)/8,0,1)
    left=np.interp(start_step-4,t,turn);right=np.interp(start_step+12,t,turn)
    theta=left+(right-left)*frac**2*(3-2*frac)
    z[:,col+1]=np.sin(frac*np.pi)**2*np.minimum(.04,abs(right-left)*.002)/.105
   rot(col+3,'y',theta+s*flex)
   goal=Rotation.from_euler('y',theta[:,None],degrees=True).apply(foot+[s*spread,0,0])
   z[:,col]=(goal[:,0]-foot[0])/.105;z[:,col+2]=-(goal[:,2]-foot[2])/.105
   if kind=='step':
    lift=np.maximum(0,s*np.sin(t*.19))**2
    z[:,col+1]=lift*.145/.105;z[:,col+2]-=lift*.18/.105
    z[:,10]-=s*.061*lift/.105
  if roll is not None:
   if getattr(roll,'uses_rig',False):roll.edit(z,rig)
   else:roll.edit(z)
 if roll is not None:body=roll.body
 rgb,_,f,_=sample(ren,840+i,edit=edit,primary=True,wear=body,observe=roll.observe if roll is not None else None)
 # Allow a pivot step when both knees remain deeply flexed.
 scores=frame_scores(f)
 deep=np.clip((f[:,:,8]-70)/25,0,1)
 bilateral=np.clip((f[:,:,8]-35)/45,0,1)
 knee=np.clip((np.maximum(scores[2],deep*bilateral*scores[1]).reshape(-1)-.14)/.86,0,1)
 y=np.stack([hip,knee,arm],1)
 if roll is not None:
  y[:,0]=.5+roll.angle/50
  rgb=roll.frame(rgb)
 elif r.random()<.32:
  b=r.integers(232,314);w=round((b-30)*224/384)
  rgb=np.stack([cv2.resize(x[30:b,112-w//2:112-w//2+w],(224,384)) for x in rgb])
 check_scene(rgb,frame_count=getattr(ren,'frame_count',240))
 return rgb,y,body
def encode(e,rgb):
 x=torch.as_tensor(rgb[::4].copy(),device='cuda').float()/255
 x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(3,0,1,2).contiguous().bfloat16()
 with torch.autocast('cuda',dtype=torch.bfloat16):z=e(x[None]).reshape(30,336,768).half()
 assert torch.isfinite(z).all()
 return z
@torch.inference_mode()
def run():
 audit='--audit' in sys.argv
 ren=Renderer(indoor=True);pics=[]
 if not audit:e=encoder()
 try:
  for i in ([0,17,34,51,60,78,105,160,174] if audit else range(192)):
   path=store/f'{i}.npz'
   if not audit and path.exists():continue
   rgb,y,body=render(ren,i)
   if audit:
    row=[]
    for j in [5,55,80,100,120,145,175,225]:
     pic=cv2.resize(rgb[j],(108,186))[:,:,::-1].copy()
     cv2.putText(pic,f'{tasks[i%8]} {y[j,1]:.2f}',(2,16),0,.42,(0,255,255),1,cv2.LINE_AA)
     row.append(pic)
    pics.append(np.hstack(row))
   else:
    np.savez(store/'tmp.npz',z=encode(e,rgb).cpu().numpy(),y=y,body=body)
    (store/'tmp.npz').replace(path)
    if i%16==0:print(i,flush=True)
 finally:ren.close()
 if audit:cv2.imwrite(str(dest/'audit.jpg'),np.vstack(pics))
if __name__=='__main__':run()
