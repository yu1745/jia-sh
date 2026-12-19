from unified_fit import Unified,torch,np,predict,copy,json,dest as previous,time
from roll8_data import store,dest

def dataset():
 x=torch.empty((288,30,336,768),dtype=torch.float16)
 ys=[];people=[];views=[];crops=[]
 for i in range(len(x)):
  path=store/f'{i}.npz'
  for _ in range(900):
   if path.exists():break
   time.sleep(1)
  with np.load(path) as a:
   x[i].copy_(torch.from_numpy(a['z']))
   ys.append(a['y']);people.append(str(a['body']))
   views.append(a['yaw']);crops.append(bool(a['crop']))
 assert not set(people[:256])&set(people[256:])
 y=torch.tensor(np.stack(ys),device='cuda',dtype=torch.float32)
 assert y.isfinite().all() and (y>=0).all() and (y<=1).all()
 return x,y,torch.tensor(np.stack(views),device='cuda').float(),np.array(crops)

def fit(seed,x,y,yaw):
 torch.manual_seed(seed)
 m=Unified(seed)
 m.load_state_dict(torch.load(previous/f'net{seed}.pt',map_location='cpu',weights_only=True))
 with torch.no_grad():
  m.q[0].normal_(0,float(m.q.std()));m.w[0].normal_(0,.01);m.b[0].zero_()
 m.cuda()
 opt=torch.optim.AdamW([dict(params=[v for n,v in m.named_parameters() if n.split('.')[0] in ['q','space','read','norm','proj']],lr=.0001),dict(params=m.blocks.parameters(),lr=.00016),dict(params=[m.pos,m.w,m.b,*m.normout.parameters()],lr=.001)],weight_decay=.02,fused=True)
 best=1e6;log=[]
 for step in range(1,481):
  ids=(2*torch.randint(112,(3,1))+torch.arange(2)).flatten()
  m.train();opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[ids].cuda())
  t=y[ids];err=(p[:,:,0]-t[:,:,0])*2
  loss=(err.square()*(1+(2*t[:,:,0]-1).abs())*(1+yaw[ids].deg2rad().sin().square())).mean()
  loss+=.35*(err[::2]-err[1::2]).square().mean()+.25*(err[:,6:]-err[:,:-6]).square().mean()
  loss+=.15*p.diff(dim=1).square().mean()+((p[:,:,1:]-t[:,:,1:]).square()*p.new_tensor([2.,.4])).mean()
  loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%60==0:
   mae=abs(predict(m,x[224:256])-y[224:256]).mean((0,1))
   metric=float(mae@mae.new_tensor([1,.35,.05]))
   log.append([step,float(loss.detach()),mae.tolist()])
   print(seed,step,mae.cpu().numpy().round(4),flush=True)
   if metric<best:state=copy.deepcopy(m.state_dict());epoch=step;best=metric
 m.load_state_dict(state)
 tmp=dest/f'net{seed}.tmp'
 torch.save(state,tmp);tmp.replace(tmp.with_suffix('.pt'))
 (dest/f'train{seed}.json').write_text(json.dumps(dict(best=epoch,log=log)))
 return predict(m,x[256:]).cpu().numpy()

if __name__=='__main__':
 torch.set_num_threads(4)
 x,y,yaw,crop=dataset()
 p=np.mean([fit(s,x,y,yaw) for s in [11,23,37]],0)
 y=y[256:].cpu().numpy()
 np.savez(dest/'test.npz',p=p,y=y,yaw=yaw[256:].cpu().numpy(),crop=crop[256:])
 print(abs(p-y).mean((0,1)))
