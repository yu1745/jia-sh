from unified_fit import Unified,torch,np,dataset,predict,copy,json
from unified_data import render,store,dest as previous
from four_data import block
from audit_scores import reference,landmarks
from generate import motion,Rotation
dest=previous.parent/'signed8'
dest.mkdir(exist_ok=True)
def targets(y):
 signed=[];views=[]
 for i in range(len(y)):
  hip,h,turn,body=render(None,i,direction_only=True)
  assert np.allclose(hip,y[i,:,0].cpu().numpy(),atol=1e-6)
  # Verify against the actual horizontal bone axes. Local +X is anatomical left.
  rig=reference(body)[0]
  assert rig.orig['LThigh'][0]>rig.orig['RThigh'][0]
  a=np.tile(motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0],(240,1))
  for col,angle in [(13,turn+40*h),(17,turn)]:
   a[:,col:col+4]=Rotation.from_euler('y',angle[:,None],degrees=True).as_quat()*[-1,-1,1,1]
  twist=landmarks(rig,a)['twist']
  assert abs(twist-40*h).max()<.05,(i,abs(twist-40*h).max())
  signed.append(.5-.5*h)
  views.append(np.abs((np.rad2deg(block(840+i)[0]['theta'])-turn+180)%360-180))
 y[:,:,0]=torch.tensor(np.stack(signed),device=y.device)
 return np.stack(views)
def fit(seed,x,y):
 torch.manual_seed(seed)
 m=Unified(seed)
 m.load_state_dict(torch.load(previous/f'net{seed}.pt',map_location='cpu',weights_only=True))
 with torch.no_grad():
  m.w[0].normal_(0,.01);m.b[0].zero_()
 m.cuda()
 opt=torch.optim.AdamW([dict(params=[v for n,v in m.named_parameters() if n.split('.')[0] in ['q','space','read','norm','proj']],lr=.00008),dict(params=m.blocks.parameters(),lr=.00013),dict(params=[m.pos,m.w,m.b,*m.normout.parameters()],lr=.001)],weight_decay=.02,fused=True)
 best=1e6;log=[]
 for step in range(1,481):
  ids=torch.randint(144,(6,))
  m.train();opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[ids].cuda())
  t=y[ids];a=2*p[:,:,0]-1;b=2*t[:,:,0]-1
  err=a-b
  pos=(err.square()*(1+2*b.abs())).mean()
  vel=(err[:,6:]-err[:,:-6]).square().mean()
  side=(torch.relu(.5*b.abs()-a*b.sign()).square()*(b.abs()>.2)).mean()
  loss=pos+.35*vel+.3*side+.025*a.diff(dim=1).square().mean()+((p[:,:,1:]-t[:,:,1:]).square()*p.new_tensor([2.,.5])).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%60==0:
   v=predict(m,x[144:160]);d=(v-y[144:160]).abs()
   active=(y[144:160,:,0]-.5).abs()>.1
   metric=float(d.mean()+d[:,:,0][active].mean())
   log.append([step,metric,d.mean((0,1)).tolist()])
   print(seed,step,np.round(log[-1][2],4),round(metric,4),flush=True)
   if metric<best:state=copy.deepcopy(m.state_dict());epoch=step;best=metric
 m.load_state_dict(state)
 torch.save(state,dest/f'net{seed}.tmp');(dest/f'net{seed}.tmp').replace(dest/f'net{seed}.pt')
 (dest/f'train{seed}.json').write_text(json.dumps(dict(best=epoch,log=log)))
 return predict(m,x[160:]).cpu().numpy()
def metrics(p,t,views):
 a=p[:,:,0]-.5;b=t[:,:,0]-.5
 rows={}
 for name,mask in [('all',views>=0),('front',views<60),('side',(views>=60)&(views<120)),('back',views>=120),('left',b<0),('right',b>0)]:
  ix=mask&(abs(b)>=.1)
  rows[name]=dict(n=int(ix.sum()),accuracy=float((a[ix]*b[ix]>0).mean()),mae=float(abs(a[ix]-b[ix]).mean()),gain=float(abs(a[ix]).mean()/abs(b[ix]).mean()))
 rows['neutral_mae']=float(abs(a[abs(b)<.005]).mean())
 rows['mae']=abs(p-t).mean((0,1)).tolist()
 return rows
if __name__=='__main__':
 torch.set_num_threads(4)
 x,y=dataset();views=targets(y)
 print('labels verified',flush=True)
 ps=np.stack([fit(s,x,y) for s in [11,23,37]])
 t=y[160:].cpu().numpy()
 np.savez(dest/'test.npz',p=ps,y=t,view=views[160:])
 stats=metrics(ps.mean(0),t,views[160:]);print(stats)
 (dest/'metrics.json').write_text(json.dumps(stats,indent=2))
