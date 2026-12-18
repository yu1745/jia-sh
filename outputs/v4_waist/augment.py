from fix_ik import *
from isolation import isolation
cs=json.loads((H/'kpop_plan.json').read_text())
out=H/'augment';out.mkdir(exist_ok=True)
cache=P/'aug';cache.mkdir(exist_ok=True)
sign=np.array([-1,-1,1,1])
def augment(a,j,c,g):
 b=a.copy()
 def rot(k):return Rotation.from_quat(a[:,k:k+4]*sign)
 def turn(k,ax,deg,left=False):
  delta=Rotation.from_euler(ax,deg[:,None],degrees=True)
  b[:,k:k+4]=(delta*rot(k) if left else rot(k)*delta).as_quat()*sign
 pitch,lum,back,proj,lean=score(-1,(c,j,a))[1].T
 twist=isolation(j,30)[0]
 edge=ramp(np.minimum(np.arange(240),np.arange(239,-1,-1)),0,14)
 gate=edge*gf((1-ramp(j[:,15:17,1].min(1),.13,.21))*(1-ramp(abs(j[:,15,1]-j[:,16,1]),.12,.29))*(1-ramp(abs(lean),32,48)),3)
 yaw=gate*15*np.tanh(gf(twist,2)/14)*(1-ramp(abs(twist),23,35))
 f=gate*gf(ramp(lean,3,20)*(1-ramp(lean,24,40)),2)
 h=gate*gf(ramp(back,.09,.46)*ramp(pitch,0,15)*ramp(lean,-4,9),2)
 turn(13,'y',yaw*g,True)
 b[:,13:17]=(Rotation.from_quat(b[:,13:17]*sign)*Rotation.from_euler('x',(g*(13*h+4*f)*(1-ramp(pitch,25,42)))[:,None],degrees=True)).as_quat()*sign
 turn(17,'x',g*(18*f+4*h))
 turn(21,'x',-g*(5*f+4*h))
 side=rot(13).as_matrix()[:,:,0]
 front=np.stack([-side[:,2],np.zeros(240),side[:,0]],1)
 front/=np.linalg.norm(front,axis=1,keepdims=True).clip(.01)
 shift=-front*(.067*h+.035*f)[:,None]
 shift[:,1]=-.018*h-.009*f-.009*(yaw/15)**2
 b[:,10:13]+=g*shift/[.105,.105,-.105]
 assert np.array_equal(a[:,53:60],b[:,53:60]) and np.array_equal(a[:,80:],b[:,80:])
 return b
def build():
 records=[]
 for i,c in enumerate(cs):
  if i in (5,7,11):continue
  a=fixed(c);j=positions(c,a)[0]
  aa=[];yy=[];metrics=[]
  for g in [0,.55,1]:
   b=augment(a,j,c,g)
   u,d,q=positions(c,b)
   z,v=score(-1,(c,u,b))
   y=np.c_[pd.labels(u,slice(0,240),c['theta']),z]
   sig=np.c_[isolation(u,30)[0],v[:,4],z[:,2]]
   check=pd.checks(u,c)
   ankle=lambda j:j[:,15:17][:,:,[0,2]]
   slip=np.linalg.norm(np.diff(ankle(u)-ankle(j),axis=0),axis=-1)
   peak=float(audit(u).max())
   metrics.append([peak,float(slip.max()),float(d.max()),check['flags']])
   aa.append(b);yy.append(y)
   if g==0:signals=[]
   signals.append(sig)
  safe=all(m[0]<.30 and m[1]<.012 and m[2]<.01 and not m[3] for m in metrics)
  np.savez(cache/f'{i}.npz',a=aa,y=yy,sig=signals)
  gains=np.max(np.abs(signals[2])-np.abs(signals[0]),axis=0)
  records.append(dict(i=i,safe=safe,metrics=metrics,gain=gains.tolist()))
  print(i,safe,gains.round(2),flush=True)
 (out/'qc.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':build()
