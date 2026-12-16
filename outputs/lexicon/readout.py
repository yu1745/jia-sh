from vocab import *
import refine
sys.path.insert(0,str(O/'motion'))
from motion import Block,six,ortho,angle,normed
class Reader(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Linear(216,96)
  self.time=nn.Parameter(torch.randn(1,30,96)*.02)
  self.stack=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(96),nn.Linear(96,36))
 def forward(self,x):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   v=self.stack(self.proj(x.reshape(len(x),30,216))+self.time).float().view(len(x),120,9)
  p=x[...,51:].cumsum(1)/6+v[...,6:]*.1
  return p-p[:,:1],v[...,:6]
def loadsplit(split):
 a=torch.from_numpy(np.load(P/(split+'.npy')))
 return inputs(a),a[:,:,51:].contiguous().cuda()
def transform(x,name):
 if name=='raw':return x.cuda()
 typ='parts' if name in ['plus','speed'] else name
 model=torch.load(H/(typ+'.pt'),weights_only=True,map_location='cuda')
 result=torch.empty_like(x,device='cuda')
 for i in range(0,len(x),768):
  a=x[i:i+768].cuda()
  z=(refine.unpack(refine.pack(a,model),model) if name=='refined' else decode(encode(a,model),model)).reshape_as(a)
  if name in ['plus','speed']:
   r=(a-z).unflatten(1,(30,4)).mean(2)
   z[:,:,51:]+=r[:,:,51:].repeat_interleave(4,1)
   if name=='plus':
    idx=model['code'][0]['idx']
    u=model['code'][0]['U'][:,-3:]
    e=(a[:,:,idx]-z[:,:,idx]).reshape(-1,len(idx)*4)
    z[:,:,idx]+=(e@u@u.T).reshape(len(a),120,-1)
  result[i:i+len(a)]=z
 return result
def truth(y):
 return y[:,:,:3]-y[:,:1,:3],y[:,:,3:].unflatten(-1,(3,3))
@torch.no_grad()
def score(m,x,y):
 m.eval()
 p,r=truth(y)
 q,a=map(torch.cat,zip(*(m(v) for v in x.split(192))))
 R=ortho(a)
 err=angle(r,R)
 d=(q-p).abs()*1000
 yaw=lambda z:torch.atan2(z[...,0,2],z[...,2,2])
 dy=yaw(R)-yaw(r)
 stats=torch.cat([err.mean(1,True),torch.rad2deg(torch.atan2(dy.sin(),dy.cos()).abs()).mean(1,True),d.mean(1),(normed(p)-normed(q)).abs().mean((1,2))[:,None],(err>90).float().mean(1,True)*100],1).cpu().numpy()
 return stats,dict(zip('rot_deg yaw_deg x_mm y_mm depth_mm norm_mae flip_pct'.split(),stats.mean(0).tolist()))
def run(name,X,Y,dev,steps=1800):
 start=time.time()
 x=transform(X,name)
 torch.manual_seed(97);m=Reader().cuda();lr=torch.tensor(.0001,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True,capturable=True,weight_decay=.02)
 ids=torch.randint(len(x),(steps,64),device='cuda')
 row=ids[0].clone()
 def step():
  opt.zero_grad(set_to_none=True)
  p,r=truth(Y[row]);q,a=m(x[row])
  dr=a-six(r);dp=q-p
  loss=2*dr.abs().mean()+4*dp.abs().mean()+.45*dr.diff(dim=1).abs().mean()+.2*(normed(q)-normed(p)).abs().mean()+2*dp.diff(dim=1).abs().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  return loss.detach()
 for i in range(steps):
  row.copy_(ids[i]);lr.fill_(.00085*min(1,(i+1)/100)*(.1+.9*math.cos(math.pi*i/steps/2)**2))
  if i<10:loss=step()
  else:
   if i==10:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
   g.replay()
  if (i+1)%600==0:print(name,i+1,loss.item(),round(time.time()-start,1),flush=True)
 assert loss.isfinite()
 torch.save(m.state_dict(),H/(name+'_head.pt'))
 del x
 v,s=score(m,transform(dev[0],name),dev[1])
 print('dev',name,s,flush=True)
 (H/(name+'_dev.json')).write_text(json.dumps(s,indent=2))
names=['raw','cont','parts','plus','speed','whole','small','long','rvq','refined']
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):
  X,Y=loadsplit('train');dev=loadsplit('dev')
  for name in (sys.argv[1:] or names):run(name,X,Y,dev)

