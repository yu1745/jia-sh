from learn import *
dims=(16,32,64,96)
def files(split):
 return np.loadtxt(H/f'adaptive_{split}_segments.csv',delimiter=',',skiprows=1)[:,:3].astype('int64')
def features(net,split,warp=False):
 x=np.load(P/f'adaptive_{split}_clips.npy',mmap_mode='r')
 rows=[]
 with torch.no_grad():
  for i in range(0,len(x),256):
   a=torch.tensor(x[i:i+256],device='cuda').float().flatten(0,1)
   if warp:
    t=torch.linspace(-1,1,24,device=a.device)
    u=11.5*(1+t+.23*(1-t*t));j=u.long().clamp_max(22)
    a=torch.lerp(a[:,j],a[:,j+1],(u-j)[None,:,None,None])
   rows.append(net(a).view(-1,4,96))
 return torch.cat(rows)
def fusion():return nn.Sequential(nn.Linear(384,384),nn.LayerNorm(384),nn.GELU(),nn.Linear(384,96)).cuda()
def norm(z,d):return F.normalize(z[:,:d])
@torch.no_grad()
def neighbors(f,ids):
 # Search a fixed cross-file candidate bank. Ignore non-mutual, weak matches.
 keep=torch.randperm(len(f),device='cuda')[:16384];q=f[keep];src=ids[keep]
 idx=[];val=[]
 for a,b in zip(f.split(1024),ids.split(1024)):
  v,i=(a@q.T).masked_fill(b[:,None]==src[None,:],-2).max(1)
  idx.append(keep[i]);val.append(v)
 i=torch.cat(idx);v=torch.cat(val)
 # Cycle consistency in feature space, not necessarily the same fragment.
 ok=((f[i[i]]*f).sum(1)>.65)&(v>.58)
 print('accepted',ok.float().mean().item(),flush=True)
 return i,ok
def run():
 torch.manual_seed(101)
 net=Net().cuda().eval();net.load_state_dict(torch.load(H/'encoder3600.pt',weights_only=True))
 ids=files('train');f=features(net,'train')
 teacher=F.normalize(f[:,0]*.5+f[:,1]*.1+f[:,2]*.25+f[:,3]*.15)
 near,ok=neighbors(teacher,torch.tensor(ids[:,0],device='cuda'))
 target=F.normalize(teacher+.3*ok[:,None]*teacher[near])
 m=fusion()
 lr=torch.tensor(.0003,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.02)
 def step():
  opt.zero_grad(set_to_none=True)
  ix=torch.randint(len(f),(256,),device='cuda')
  a=f[ix];b=target[ix]
  z=m((a*(torch.rand(256,4,1,device='cuda')>.08)).flatten(1))
  y=b@b.T
  loss=sum(((norm(z,d)@norm(z,d).T-y)**2).mean() for d in dims)+.2*(1-(norm(z,96)*b).sum(1)).mean()
  loss.backward();opt.step()
  return loss.detach()
 for t in range(3200):
  lr.fill_(.0015*(.1+.9*math.cos(math.pi*t/6400)**2))
  if t<10:loss=step()
  else:
   if t==10:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
   g.replay()
  if t%800==799:print(t+1,float(loss),flush=True)
 torch.save(m.state_dict(),H/'fusion.pt')
 with torch.no_grad():
  for part in ['train','dev','test']:
   a=f if part=='train' else features(net,part)
   z=m(a.flatten(1))
   np.savez_compressed(H/f'{part}_embedding.npz',segments=files(part),embedding=norm(z,96).cpu().numpy())
  warped=features(net,'test',True);zw=m(warped.flatten(1))
  labels=torch.arange(len(z),device='cuda')
  out={}
  for d in dims:
   b=norm(z,d);c=norm(zw,d)
   match=(c@b.T).argmax(1)
   out[d]=dict(top1=float((match==labels).float().mean()),mean_cos=float((b*c).sum(1).mean()))
  out['single']=dict(top1=float(((warped[:,0]@a[:,0].T).argmax(1)==labels).float().mean()))
  print(out);(H/'dimensions.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):run()
