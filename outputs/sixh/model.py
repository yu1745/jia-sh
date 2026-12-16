"""Motion token model with explicit scale change and temporal residuals."""
from common import torch,nn,F,TokenVideo
class NewModel(TokenVideo):
 def __init__(self,arch):
  super().__init__((512,8,8))
  self.arch=arch
  if arch=='rgb18':
   from torchvision.models import resnet18
   net=resnet18(weights=None)
   self.encoder=nn.Sequential(*list(net.children())[:7]).to(memory_format=torch.channels_last)
   self.adapter=nn.Sequential(nn.Conv2d(384,64,1,bias=False),nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,64,3,1,1,bias=False),nn.BatchNorm2d(64)).to(memory_format=torch.channels_last)
   nn.init.constant_(self.adapter[-1].weight,.01)
   self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
   self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
   arch='perspective'
  # The same 17 heatmaps give a projected length and uncertainty for each pair.
  edges=[(5,6),(11,12),(5,11),(6,12),(0,5),(0,6),(5,7),(6,8),(7,9),(8,10),(11,13),(12,14),(13,15),(14,16),(5,12),(6,11)]
  self.register_buffer('left',torch.tensor([a for a,b in edges]))
  self.register_buffer('right',torch.tensor([b for a,b in edges]))
  self.geom=nn.Sequential(nn.Linear(100,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,512))
  self.detail=nn.Sequential(nn.Linear(512+100,192),nn.LayerNorm(192),nn.GELU())
  self.smooth=nn.Sequential(nn.Conv1d(192,192,3,padding=1),nn.GroupNorm(12,192),nn.SiLU(),nn.Conv1d(192,192,3,padding=1))
  self.residual=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,108))
  for layer in [self.geom[-1],self.residual[-1]]:
   nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
  if arch in ('fine','pyramid','perspective'):
   self.refine=nn.Sequential(nn.Conv2d(64,64,3,1,1,bias=False),nn.BatchNorm2d(64),nn.SiLU(),nn.Conv2d(64,64,3,1,1,bias=False),nn.BatchNorm2d(64))
   nn.init.zeros_(self.refine[-1].weight)
  if arch in ('pyramid','perspective'):
   self.fine=nn.Sequential(nn.Conv2d(48,48,3,1,1,bias=False),nn.BatchNorm2d(48),nn.SiLU(),nn.Conv2d(48,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.SiLU())
   self.fuse=nn.Sequential(nn.Conv2d(128,96,3,1,1,bias=False),nn.BatchNorm2d(96),nn.SiLU(),nn.Conv2d(96,64,3,1,1,bias=False),nn.BatchNorm2d(64))
   nn.init.zeros_(self.fuse[-1].weight)
   self.part=nn.Sequential(nn.Linear(128,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,16))
   self.motion=nn.Sequential(nn.Linear(17*16,256),nn.LayerNorm(256),nn.SiLU())
   self.context=nn.Sequential(nn.Conv1d(256,256,3,padding=1),nn.GroupNorm(16,256),nn.GELU(),nn.Conv1d(256,512,3,padding=1))
   nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
   self.fine.to(memory_format=torch.channels_last);self.fuse.to(memory_format=torch.channels_last)
  if arch=='perspective':
   # Estimate apparent metric scale and camera range independently of the motion head.
   self.camera_proj=nn.Sequential(nn.Linear(512+100+34,192),nn.LayerNorm(192),nn.SiLU())
   self.camera_net=nn.Sequential(nn.Conv1d(192,192,3,padding=1),nn.GroupNorm(12,192),nn.SiLU(),nn.Conv1d(192,192,3,padding=1))
   self.camera_out=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,12))
   self.correction=nn.Sequential(nn.Linear(192+12+12,96),nn.SiLU(),nn.Linear(96,12))
   for mod in (self.camera_out,self.correction):
    nn.init.zeros_(mod[-1].weight);nn.init.zeros_(mod[-1].bias)
 def forward(self,x):
  b=len(x)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   raw=x.flatten(0,1).permute(0,3,1,2)
   if hasattr(self,'fine'):
    f=self.stem[0](raw)
    a=self.stem[3](self.stem[2](self.stem[1](f)))
    detail=self.fine(f)
    a=a+self.fuse(torch.cat([a,detail],1))
   else:a=self.stem(raw)
   if hasattr(self,'encoder'):
    rgb=((raw[:,3:6]+raw[:,6:9])*.25+.5-self.mean)/self.std
    for layer in self.encoder[:6]:rgb=layer(rgb)
    deep=self.encoder[6](rgb)
    a=a+self.adapter(torch.cat([rgb,F.interpolate(deep,scale_factor=2,mode='nearest')],1))
   if hasattr(self,'refine'):a=a+self.refine(a)
   hm=self.heat(a).flatten(2).float()
   v=self.visual(a).reshape(b,x.size(1),96).float()
  mask=hm.softmax(-1)
  u=(mask@self.grid).reshape(b,x.size(1),17,2)
  feats=self.localfeat(mask@a.flatten(2).transpose(1,2).float())
  hip=u[:,:,11:13].mean(2);sh=u[:,:,5:7].mean(2)
  tr=torch.cat([hip,sh,(sh-hip).mul(self.plane).norm(dim=-1,keepdim=True),u[:,:,15:17,1].mean(2,True),u[:,:,0,1:]],-1)
  key=torch.cat([(hip-.5)*3,(tr-tr[:,:1])*10],-1)
  xy=(u-hip.unsqueeze(2))*self.plane
  z=self.proj(torch.cat(((xy*3).flatten(2),feats.reshape(b,x.size(1),-1),v),-1))+self.path(key)
  if x.size(1)==self.time.size(1):z=z+self.time
  else:z=z+F.interpolate(self.time.transpose(1,2),size=x.size(1),mode='linear',align_corners=False).transpose(1,2)
  lengths=(xy.index_select(2,self.left)-xy.index_select(2,self.right)).square().sum(-1).add(.0004).sqrt()
  spread=((mask@self.grid.square()).reshape_as(u)-u.square()).clamp_min(1e-6).sqrt().flatten(2)
  features=torch.cat([lengths*3,spread*12],-1)
  geom=torch.cat([features,(features-features.mean(1,True))*3],-1)
  z=z+self.geom(geom)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   if hasattr(self,'fine'):
    pockets=mask@torch.cat([a,detail],1).flatten(2).transpose(1,2)
    embedding=self.motion(self.part(pockets).reshape(b,x.size(1),-1))
    z=z+self.context(embedding.transpose(1,2)).transpose(1,2)
   for block in self.blocks:z=block(z)
   if hasattr(self,'semantic'):return self.semantic(z).float()
   d=self.detail(torch.cat([z,geom],-1))
   d=d+self.smooth(d.transpose(1,2)).transpose(1,2)
  out=self.head(z.float())+self.residual(d.float())
  path=out[...,96:]
  if hasattr(self,'camera_proj'):
   ca=self.camera_proj(torch.cat([z.float(),geom,xy.flatten(2)*4],-1))
   ca=ca+self.camera_net(ca.transpose(1,2)).transpose(1,2)
   pred=self.camera_out(ca)*.15
   self.view_prediction=pred.reshape(b,100,3)
   span=pred.reshape(b,100,3)[:,:,0]
   # Log apparent scale and its first difference are predictions from RGB.
   signals=torch.stack([span,(span-span.mean(1,True))*10,torch.diff(span,dim=1,prepend=span[:,:1])*50],-1)
   path=path+self.correction(torch.cat([ca,path,signals.reshape(b,25,12)],-1))
  path=path.reshape(b,100,3)*.25
  velocity=torch.diff(path,dim=1,prepend=path[:,:1])*30
  return out[...,:96],velocity.reshape(b,25,12),hm

