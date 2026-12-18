import numpy as np,sys,json
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d as gf
H=Path(__file__).resolve().parent;R=H.parents[1];W=R/'work';P=R/'cache/v4_waist'
sys.path[:0]=[str(H.parent/'factorial_v5'),str(H.parent/'temporal_v5/native')]
from dataset import recipes
from native_gl import Rig,motion
lab=np.load(W/'semantic_v4/labels.npz')
N=int(lab['train_end']);D=int(lab['dev_end'])
rigs={}
names=['pelvis_pitch','lumbar_flexion','hip_push_back','chest_projection']
def ramp(x,a,b):
 t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def score(i,pair=None):
 c=recipes[i] if pair is None else pair[0];key=c['wear']
 assert pair is not None or c['id']==lab['ids'][i]
 if key not in rigs:rigs[key]=Rig(W/'rocket'/(key+'.glb'))
 o=rigs[key].orig
 raw=motion(c) if pair is None or len(pair)<3 else pair[2]
 def rot(k):return Rotation.from_quat(raw[:,k:k+4]*[-1,-1,1,1]).as_matrix()
 A=rot(13);B=rot(17);T=B@rot(21)
 if pair is None:
  a=np.load(W/'semantic_v4/rig'/('%d.npz'%lab['source_rows'][i]))
  j=a['j'][int(a['offset']):][:240]
 else:j=pair[1]
 hip=j[:,11:13].mean(1);knee=j[:,13:15].mean(1);neck=j[:,3]
 side=A[:,:,0];front=np.stack([-side[:,2],np.zeros(240),side[:,0]],1)
 front/=np.linalg.norm(front,axis=1,keepdims=True).clip(.01)
 dot=lambda x,y:(x*y).sum(1)
 angle=lambda w:np.degrees(np.arctan2(dot(w,front),w[:,1]))
 pitch=angle(A[:,:,1]);lum=np.degrees(np.arcsin(np.clip(-(A.transpose(0,2,1)@B)[:,1,2],-1,1)))
 lum=(lum+180)%360-180
 axis=neck-hip;length=np.linalg.norm(axis,axis=1)
 lean=angle(axis)+np.degrees(np.arctan2(-o['Neck'][2],o['Neck'][1]-o['Pelvis'][1]))
 # Sternum proxy is Spine2 relative to hip-neck chord, measured normal to that chord.
 def curve(x,z):return (x[:,2]*z[:,1]-x[:,1]*z[:,2])/(z[:,1]**2+z[:,2]**2).clip(.01)
 def local(x):return np.c_[x[:,0],x[:,1],dot(x,front)]
 neutral=curve((o['Spine2']-o['Pelvis'])[None],(o['Neck']-o['Pelvis'])[None])
 proj=curve(local(j[:,4]-hip),local(axis))-neutral
 back=dot(knee-hip,front)/np.linalg.norm(knee-hip,axis=1).clip(.2)
 valid=(1-ramp(abs(lean),55,80))*(1-ramp(abs(pitch),60,85))*(1-ramp(abs(angle(T[:,:,1])),65,85))
 still=1-ramp(abs(j[:,15,1]-j[:,16,1]),.11,.25)
 turn=1-ramp(abs(dot(T[:,:,0],front)),.48,.9)
 vals=np.c_[pitch,lum,back,proj,lean]
 pitch,lum,back,proj,lean=gf(vals,1.35,axis=0).T
 signed=lambda x,l,u:np.sign(x)*ramp(abs(x),l,u)
 # Require a standing base and reject unsupported high kicks for new channels.
 floor=np.min(j[:,15:17,1],axis=1)
 stand=ramp(hip[:,1]-knee[:,1],.035,.175)*(1-ramp(floor,.14,.23))
 # Both thighs must move forward of pelvis. Suppress one-leg steps and deep squats.
 both=np.minimum(*[dot(j[:,k]-hip,front)/np.linalg.norm(j[:,k]-hip,axis=1).clip(.2) for k in (13,14)])
 push=ramp(back,.18,.65)*ramp(lean,4,25)*still*ramp(both,.02,.28)*ramp(pitch,3,18)
 # Sternum protrusion and spine extension must agree. Avoid a forward bow.
 push*=ramp(dot(j[:,15:17].mean(1)-hip,front),-.025,.12)*(1-ramp(back,.68,.88))*(1-ramp(lean,33,52))
 puff=ramp(proj,.022,.085)*ramp(pitch-angle(T[:,:,1]),7,22)*(1-ramp(angle(T[:,:,1]),-4,9))*(1-ramp(abs(lean),14,30))*turn*still
 x=np.c_[signed(pitch,5,32),signed(lum,6,32)*turn,push,puff]*stand[:,None]
 return gf(x*valid[:,None],1,axis=0),vals
if __name__=='__main__':
 x,v=map(np.array,zip(*(score(i) for i in range(len(lab['ids'])))))
 assert np.isfinite(x).all()
 np.savez(P/'scores.npz',x=x.astype('f'),values=v)
 rng=np.random.default_rng(20261220);rows=[];used=set()
 for k in range(4):
  for sign in ([1,1] if k>=2 else [1,-1]):
   y=x[:N,:,k]*sign
   ids=np.flatnonzero((y>=.35).sum(1)>=8)
   print(names[k],sign,len(ids),(y>=.35).mean().round(4))
   for i in [i for i in rng.permutation(ids) if recipes[i]['id'] not in used]:
    if recipes[i]['id'] in used:continue
    used.add(recipes[i]['id']);f=int(rng.choice(np.flatnonzero(y[i]>=.35)))
    rows.append([k,int(i),f,round(float(x[i,f,k]),2),np.round(v[i,f],3).tolist()])
    if len(rows)%2==0:break
 (H/'review.json').write_text(json.dumps(rows,indent=1))
