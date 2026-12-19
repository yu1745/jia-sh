"""Controlled paired interventions; labels are clip amplitudes."""
from action_cache_paths import action_cache
import sys,json,time,itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'outputs/v4_waist'))
cache=action_cache('v1')
out=root/'artifacts/action_query/v1'
for p in (cache,out):p.mkdir(exist_ok=True,parents=True)
names=['hip','squat','arm','bend','chest']
def plan():
 rng=np.random.default_rng(202612)
 result=[]
 for split,count,people in [('train',480,['01','03','05','07','08','09']),('dev',60,['01','03','05','07','08','09']),('test',120,['01','03','05','07','08','09']),('new',120,['02','04'])]:
  for n in range(count):
   axis=n%5
   others=[j for j in range(5) if j!=axis]
   num=2 if split in ('test','new') else int(n%4!=0)
   base=rng.choice(others,num,replace=False)
   y=np.zeros(5);y[base]=rng.uniform(.32,1,num)
   c=dict(split=split,axis=axis,body=people[int(rng.integers(len(people)))],theta=float(np.deg2rad(rng.choice([0,90,180])+rng.uniform(-20,20))),phase=rng.uniform(-np.pi,np.pi,5).tolist(),period=rng.integers(13,20,5).tolist())
   result.append(dict(c,y=y.tolist()))
   y[axis]=rng.uniform(.32,1)
   result.append(dict(c,y=y.tolist()))
 for n in range(0,len(result),12):
  for item in result[n:n+12]:item.update(body=result[n]["body"],theta=result[n]["theta"])
 return result
def motion(c):
 a=np.zeros((20,87),'f')
 for k in [13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83]:a[:,k+3]=1
 def rot(k,axis,d):a[:,k:k+4]=Rotation.from_euler(axis,d[:,None],degrees=True).as_quat()*[-1,-1,1,1]
 waves=np.cos(np.arange(20)[:,None]*2*np.pi/c['period']+c['phase'])
 hip,squat,arm,bend,chest=(np.array(c['y'])*np.column_stack([waves[:,0],.5+.5*waves[:,1],waves[:,2],.5+.5*waves[:,3],.5+.5*waves[:,4]])).T
 rot(13,'y',hip*40)
 rot(17,'x',bend*45)
 rot(21,'x',-chest*32)
 a[:,11]=(-.058-.19*squat)/.105
 for s,k,f in [(1,37,53),(-1,64,80)]:
  a[:,f]=s*.085/.105
  rot(k,'z',s*(-12+25*np.array(c['y'])[2])+arm*37)
 return a
def run(jobs=None,cache=cache,out=out,skip=0):
 import cv2,torch
 from restart_rgb import Renderer,recipes,backbone,load_file
 from angle_layers import verify
 if jobs is None:jobs=plan()
 path=out/'plan.json';text=json.dumps(jobs)
 if path.exists():assert path.read_text()==text
 else:path.write_text(text)
 ren=Renderer(indoor=False)
 base=dict(recipes[1238],distance=3.45,aim=.88,height=.95,offset=0.,fov=41.,black=False,sleeve='0',pants='0',tint=16777215)
 # The renderer batches 240 frames under one camera. Group six pairs per call.
 e=backbone();e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(root/'work/jepa/model.safetensors')),strict=True);e.eval()
 rng=np.random.default_rng(512)
 samples=set(rng.choice(len(jobs)//12,12,replace=False))
 start=time.time()
 with torch.inference_mode():
  for n in range(skip,len(jobs)//12):
   block=jobs[n*12:n*12+12]
   file=cache/f'{n}.npy'
   if file.exists():continue
   c=block[0];rig,_=ren.load(c['body'])
   a=np.concatenate([motion(j) for j in block])
   assert np.isfinite(a).all()
   angles=np.concatenate([40*j['y'][0]*np.cos(np.arange(20)*2*np.pi/j['period'][0]+j['phase'][0]) for j in block])
   verify(rig,a,angles)
   rgb=ren.render(dict(base,wear=c['body'],theta=c['theta'],**c.get('style',{})),data=a)
   if n in samples:
    i=int(np.argmax(np.abs(a[20:40,14])))+20
    cv2.imwrite(str(out/f'pair{n}.jpg'),np.hstack([rgb[i-20],rgb[i]])[:,:,::-1])
   x=torch.as_tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
   x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
   with torch.autocast('cuda',dtype=torch.bfloat16):z=e(x).reshape(12,10,336,768).half()
   assert torch.isfinite(z).all()
   np.save(cache/'tmp.npy',z.cpu().numpy());(cache/'tmp.npy').replace(file)
   if n%10==0:print(n,round(time.time()-start,1),flush=True)
 ren.close()
if __name__=='__main__':run()
