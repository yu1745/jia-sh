from c_score import *
def train():
 m=new().train()
 m.mix=torch.tensor(cmix,device="cuda")
 opt=torch.optim.AdamW([dict(params=m.parameters(),lr=4e-5),dict(params=[],lr=2e-6)],weight_decay=.025,fused=True)
 y=relabel();torch.manual_seed(234)
 loss=[]
 for j,i in enumerate(tr):
  opt.zero_grad(set_to_none=True)
  x=load(None,i,0)
  g=torch.from_numpy(y[i]).cuda()[None]
  mask=(torch.rand(1,30,device='cuda')<.12).repeat_interleave(2,dim=1)
  l=objective(m,x,g,mask)@x.new_tensor([2.,.35,1.3,.24,.055],dtype=torch.float32)
  l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step();loss.append(l.item())
  if j%16==15:print(j+1,np.mean(loss[-16:]),flush=True)
 torch.save(dict(model=m.state_dict(),mix=m.mix,loss=loss),dest/'C.pt')
 return m.eval()
@torch.no_grad()
def predict(m):
 e=reproduce.core()
 ids=[*test,*[f's{i}' for i in range(32,40)],*[f'r{i}' for i in range(10)]]
 result=[]
 for i in ids:
  result.append(m(feat(e,i))[0].cpu())
 torch.save(torch.cat(result),dest/'C_pred.pt')
if __name__=='__main__':predict(train())
