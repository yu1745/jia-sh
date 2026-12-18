from e_train import *
from sklearn.metrics import average_precision_score
cols=[13,4,35,36]
class Calibrator(nn.Module):
 def __init__(self):
  super().__init__()
  self.context=nn.Sequential(nn.Linear(76,48),nn.GELU(),nn.Linear(48,8))
  nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
 def forward(self,q):
  h=self.context(torch.cat([q,q.abs()],-1))
  v=q[...,cols].abs()
  p=6*(v-.35)+h[...,:4]
  mag=.35+.65*torch.sigmoid(4*(v-.55)+h[...,4:])
  return p,mag
@torch.no_grad()
def training_inputs():
 m=ActionOnly()
 m.load_state_dict(torch.load(dest/'D_synth.pt',map_location='cpu',weights_only=True)['model'])
 m.cuda().eval()
 y,s=targets();xs=[];ys=[]
 for j,i in enumerate(tr):
  syn=j%4==3
  xs.append(m(load(None,f's{j//4}' if syn else i,0)))
  ys.append(s[j//4] if syn else y[i])
 return torch.cat(xs),torch.tensor(np.stack(ys),device='cuda')
def run():
 x,y=training_inputs()
 raw=np.load(dest/'D_synth_scores.npy')
 torch.manual_seed(234)
 m=Calibrator().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.03)
 t=y[...,cols].abs();a=(t>=.35).float()
 w=torch.cat([torch.ones_like(a[:,:,:2]),y[:,:,39:41]],2)
 pos=((1-a)*w).sum((0,1))/(a*w).sum((0,1)).clamp_min(1)
 for step in range(160):
  opt.zero_grad(set_to_none=True)
  p,mag=m(x)
  l=(F.binary_cross_entropy_with_logits(p,a,pos_weight=pos.sqrt(),reduction='none')*w).mean()+((mag-t).square()*a*w).sum()/(a*w).sum()
  l.backward();opt.step()
 torch.save(m.state_dict(),dest/'F.pt')
 with torch.no_grad():
  p,mag=m(torch.tensor(raw,device='cuda'))
  np.save(dest/'F_scores.npy',np.concatenate([raw,p.cpu().numpy(),mag.cpu().numpy()],2))
if __name__=='__main__':run()
