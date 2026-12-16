from learn import *
def velocity(x):
 center=(x[:,:,5:7].mean(2)+x[:,:,11:13].mean(2))*.5
 h=x-center[:,:,None]
 a=torch.cat([h[:,:,:1],h[:,:,3:],center[:,:,None]],2).flatten(2)
 return torch.diff(a,dim=1,prepend=a[:,:1])*30
class Detector(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Conv1d(96,64,1)
  self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(64,64,5,padding=2*r,dilation=r),nn.BatchNorm1d(64),nn.SiLU(),nn.Conv1d(64,64,1)) for r in [1,2,4,8,8])
  self.out=nn.Conv1d(64,1,1)
 def forward(self,x):
  v=velocity(x)
  a=torch.cat([v,v.abs()],2).transpose(1,2)
  a=a/(F.avg_pool1d(a.square().mean(1,True),25,1,12,count_include_pad=False)+.0025).sqrt()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=self.proj(a)
   for b in self.blocks:z=z+b(z)
   return self.out(z).float().squeeze(1)
def resample(x,t):
 ix=torch.arange(len(x),device=x.device)[:,None]
 i=t.floor().long().clamp(0,x.shape[1]-2)
 return torch.lerp(x[ix,i],x[ix,i+1],(t-i).clamp(0,1).view(*i.shape,*([1]*(x.ndim-2))))
def objective(x,logit):
 # A cut earns high weight where neighboring motion directions are coherent within
 # each side and disagree across it. No manually placed boundaries.
 v=velocity(x);v=F.normalize(v,dim=2,eps=.4)
 s=F.pad(v.cumsum(1),(0,0,1,0))
 sal=0
 for r in [4,9,16]:
  left=(s[:,18:102]-s[:,18-r:102-r])/r
  right=(s[:,18+r:102+r]-s[:,18:102])/r
  sal=sal+(left-right).square().sum(2)*.25
 q=logit[:,18:102]
 weights=(sal*4.5).softmax(1)
 return -(weights*q.log_softmax(1)).sum(1).mean()
def train(steps=2400):
 torch.manual_seed(297)
 x=bank('train');m=Detector().cuda()
 lr=torch.tensor(.0003,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01,capturable=True,fused=True)
 t=torch.arange(120,device='cuda')[None].float()
 stat=torch.zeros(2,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  a=x[torch.randint(len(x),(128,),device='cuda')]
  u=t+torch.sin(t*math.pi/119)*(torch.rand(128,1,device='cuda')-.5)*36
  b=resample(a,u)
  b=b*(.65+.7*torch.rand(128,1,17,1,device='cuda'))
  p,q=m(torch.cat([a,b])).chunk(2)
  ls=(objective(a,p)+objective(b,q))*.5
  l=resample(p,u)[:,24:-24];r=q[:,24:-24]
  consistent=1-F.cosine_similarity(l-l.mean(1,True),r-r.mean(1,True),dim=1).mean()
  loss=ls+.65*consistent+.001*(p.mean().square()+q.mean().square())
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
  stat.add_(torch.stack([ls.detach(),consistent.detach()]))
 start=time.time()
 for i in range(steps):
  lr.fill_(.001*min((i+1)/100,1)*(.08+.92*math.cos(math.pi*i/steps/2)**2))
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  if (i+1)%300==0:
   print(i+1,(stat/300).tolist(),time.time()-start,flush=True)
   assert stat.isfinite().all()
   stat.zero_()
 torch.save(m.state_dict(),H/'boundaries.pt')
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):train()
