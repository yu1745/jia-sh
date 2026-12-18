from competition import *
from bulk_train import metrics
suspects=['bounce','body_wave','hip_hike','weight_shift']
def fit(tag):
 m=ActionOnly()
 m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt',map_location='cpu',weights_only=True))
 m.mix=torch.tensor(cmix);m.cuda().train()
 opt=torch.optim.AdamW(m.parameters(),lr=4e-5,weight_decay=.025,fused=True)
 torch.manual_seed(234)
 out=[]
 shared=[p for k,p in m.named_parameters() if not k.startswith(('restore','actions.2'))]
 for j,i in enumerate(tr):
  opt.zero_grad(set_to_none=True)
  x=load(None,i,0);g=torch.tensor(y[i],device='cuda')[None]
  mask=(torch.rand(1,30,device='cuda')<.12).repeat_interleave(2,dim=1)
  q=m(x,mask)
  l=objective_only(q,g)
  each=((q[:,:,:32]-g[:,:,:32]).square()*(1+3*g[:,:,:32].abs())).mean((0,1))*2/32
  hip=each[13]
  other=each[[keys.index(k) for k in suspects]].sum()
  if tag=='replay':
   def gradient(loss):
    return torch.cat([v.flatten() for v in torch.autograd.grad(loss,shared,retain_graph=True)])
   a=gradient(hip)
   values=[j,i,int((g[:,:,13].abs()>=.35).sum())]
   for o in [l-hip,other,*[each[keys.index(k)] for k in suspects+['turn','level','chest_twist','hip_side']]]:
    b=gradient(o);values.extend([float(F.cosine_similarity(a,b,dim=0)),float(a.dot(b)/a.dot(a).clamp_min(1e-14))])
   out.append(values)
  elif tag=='remove':l=l-other
  elif tag=='no_chest':l=l-each[7]
  elif tag=='no_turn':l=l-each[10]
  elif tag=='no_both':l=l-each[7]-each[10]
  elif tag=='only':l=hip
  elif tag=='hip_up':l=l+4*hip
  l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if j%32==31:print(tag,j+1,flush=True)
 if tag=='replay':
  old=torch.load(dest/'D.pt',map_location='cpu',weights_only=True)['model']
  print('diff',max(float((old[k]-p.detach().cpu()).abs().max()) for k,p in m.named_parameters()),flush=True)
  np.save(where/'grad.npy',out)
 return m.eval()
if __name__=='__main__':
 y=targets()[0]
 ms={k:fit(k) for k in ['no_chest','no_turn','no_both']}
 result={k:[] for k in ms}
 with torch.no_grad():
  xt=read(data['idx'][test])
  for x in xt.split(8):
   xx=x.cuda()
   for k,m in ms.items():result[k].append(m(xx).cpu())
  for k,v in result.items():
   pred=torch.cat(v).numpy()
   np.save(where/f'{k}.npy',pred)
   print(k,metrics(pred[:,:,13],y[test,:,13]),flush=True)
