from joint_train import *
from pure_net import Pure
OUT=H/('dual_fast' if '--fast-free' in sys.argv else 'dual');OUT.mkdir(exist_ok=True)
class DualEncoder(Pure):
 def __init__(self):
  super().__init__(False)
  self.free=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,64),nn.LayerNorm(64))
 def forward(self,x):
  spatial,context=self.features(x)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   token=self.head(context).float()
   extra=self.free(torch.cat([spatial,context],-1)).float()
  return torch.cat([F.normalize(token,dim=-1),extra],-1)
class Fusion(nn.Module):
 def __init__(self,original):
  super().__init__()
  self.token=original
  self.free=nn.Linear(64,288,bias=False)
  nn.init.zeros_(self.free.weight)
 def forward(self,x):
  # Decoder.forward applies a gain of five to its inputs. Keep it only for motion tokens.
  return self.token(x[...,:32])+self.free(x[...,32:]/5.)
class DualDecoder(Decoder):
 def __init__(self):
  super().__init__(288,6)
  self.proj=Fusion(self.proj)
def initialize():
 v=DualEncoder()
 diff=v.load_state_dict(torch.load(O/'pure/long.pt',map_location='cpu',weights_only=True)['state'],strict=False)
 assert not diff.unexpected_keys and all(k.startswith('free.') for k in diff.missing_keys)
 m=DualDecoder()
 sd=torch.load(D/'mix/decoder.pt',map_location='cpu',weights_only=True)['state']
 diff=m.load_state_dict({('proj.token.'+k[5:] if k.startswith('proj.') else k):val for k,val in sd.items()},strict=False)
 assert diff.missing_keys==['proj.free.weight'] and not diff.unexpected_keys
 return v.cuda().to(memory_format=torch.channels_last),m.cuda()
def restore():
 ck=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)
 v=DualEncoder();m=DualDecoder()
 v.load_state_dict(ck['encoder']);m.load_state_dict(ck['decoder'])
 return v.cuda().to(memory_format=torch.channels_last).eval(),m.cuda().eval()
@torch.no_grad()
def embed(v,x):
 return torch.cat([v(b.cuda().float()/127.5-1) for b in x.split(4)])
def save_dual(step,d,m,v):
 torch.save(dict(step=step,dev=d,encoder=v.state_dict(),decoder=m.state_dict()),OUT/'best.pt')
if __name__=='__main__':
 from fit_dual import fit
 with torch.cuda.stream(torch.cuda.Stream()):
  v,m=initialize()
  x,y,cs,z,val,dev=read()
  print('parameters',sum(p.numel() for p in list(v.parameters())+list(m.parameters())),flush=True)
  fit(v,m,x,y,cs,val,dev)
