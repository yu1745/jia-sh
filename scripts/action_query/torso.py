from generate import *
def check():
 import cv2
 from restart_rgb import Renderer,recipes
 ren=Renderer(indoor=False)
 rows=[];pics=[]
 for body in ['01','02','03','04','05','07','08','09']:
  rig,_=ren.load(body)
  def bone(name):
   return rig.joint_ids[next(j for j in rig.joints if rig.names[j]==name)]
  cases=[(0,0),(32,0),(0,32),(32,32),(45,32)]
  batch=[]
  for bend,chest in cases:
   a=motion(dict(y=[0,0,0,bend/45,chest/32],period=[18]*5,phase=[0]*5))
   mat=rig.matrices(a).transpose(0,1,3,2)
   def pitch(k):
    r=mat[:,bone(k)]
    return np.degrees(np.arctan2(r[:,2,1],r[:,1,1]))
   u=pitch('Spine1');v=pitch('Spine2')
   wave=.5+.5*np.cos(np.arange(20)*2*np.pi/18)
   assert np.allclose(u,bend*wave,atol=.001) and np.allclose(u-v,chest*wave,atol=.001)
   def pos(k):
    m=mat[0,bone(k)]
    return m[:3,:3]@rig.orig[k]+m[:3,3]
   rows.append([body,bend,chest,float(u[0]),float(v[0]),float(pos('Neck')[2])])
   batch.append(a)
  if body in ['01','02','04']:
   c=dict(recipes[1238],distance=3.45,aim=.88,height=.95,offset=0.,fov=41.,black=False,sleeve='0',pants='0',tint=16777215,wear=body,theta=np.pi/2)
   x=ren.render(c,data=np.concatenate(batch+[batch[0]]*7))
   pics.append(np.hstack(x[:100:20])[:,:,::-1])
 ren.close()
 folder=out.parent/'v2';folder.mkdir(exist_ok=True)
 (folder/'torso.json').write_text(json.dumps(rows,indent=2))
 cv2.imwrite(str(folder/'torso.jpg'),np.vstack(pics))
 print(rows[:5])
if __name__=='__main__':check()
