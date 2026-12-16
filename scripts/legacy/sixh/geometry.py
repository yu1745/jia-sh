from pathlib import Path
p=Path('outputs/sixh/common.py')
s=p.read_text()
s=s.replace("    if num not in self.cache:", """     if getattr(self,'view',False):
      camera_targets=torch.from_numpy(np.load(f.with_suffix('.view.npy')))
      self.labels[num]=(*self.labels[num],camera_targets)
    if num not in self.cache:""")
p.write_text(s)
p=Path('outputs/sixh/model.py')
s=p.read_text().replace("'pyramid2'","'perspective'")
s=s.replace(' def forward(self,x):',"""  if arch=='perspective':
   # Estimate apparent metric scale and camera range independently of the motion head.
   self.camera_proj=nn.Sequential(nn.Linear(512+100+34,192),nn.LayerNorm(192),nn.SiLU())
   self.camera_net=nn.Sequential(nn.Conv1d(192,192,3,padding=1),nn.GroupNorm(12,192),nn.SiLU(),nn.Conv1d(192,192,3,padding=1))
   self.camera_out=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,12))
   self.correction=nn.Sequential(nn.Linear(192+12+12,96),nn.SiLU(),nn.Linear(96,12))
   for mod in (self.camera_out,self.correction):
    nn.init.zeros_(mod[-1].weight);nn.init.zeros_(mod[-1].bias)
 def forward(self,x):""")
s=s.replace('  path=out[...,96:].reshape(b,100,3)*.25',"""  path=out[...,96:]
  if self.arch=='perspective':
   ca=self.camera_proj(torch.cat([z.float(),geom,xy.flatten(2)*4],-1))
   ca=ca+self.camera_net(ca.transpose(1,2)).transpose(1,2)
   pred=self.camera_out(ca)*.15
   self.view_prediction=pred.reshape(b,100,3)
   span=pred.reshape(b,100,3)[:,:,0]
   # Log apparent scale and its first difference are predictions from RGB.
   signals=torch.stack([span,(span-span.mean(1,True))*10,torch.diff(span,dim=1,prepend=span[:,:1])*50],-1)
   path=path+self.correction(torch.cat([ca,path,signals.reshape(b,25,12)],-1))
  path=path.reshape(b,100,3)*.25""")
p.write_text(s)
p=Path('outputs/sixh/fit.py')
s=p.read_text().replace(' reader=Reader()',""" reader=Reader()
 reader.view=arch=='perspective'
 aux=torch.empty((8,100,3),device='cuda')""").replace('zip((j,c,u),target)','zip((j,c,u,aux),target)')
s=s.replace('  if cfg.depth:',"""  if reader.view:
   ground=torch.where(rev.reshape(8,1,1),aux.flip(1),aux) if cfg.reverse else aux
   err=m.view_prediction-ground
   span=err[:,:,0]
   objective=objective+cfg.project*(span.abs().mean()+2*(span-span.mean(1,True)).abs().mean()+.12*err[:,:,1:].abs().mean())
  if cfg.depth:""")
s=s.replace('soft=0,prob=', 'soft=0,project=.38,prob=')
p.write_text(s)
