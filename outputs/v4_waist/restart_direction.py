from restart_train import *
def metrics_phase(pred,h):
 mask=np.abs(h)>=.35
 z=dict(r=float(gp.corr(pred,h)),mae=float(abs(pred-h).mean()),strong=float(abs(pred-h)[mask].mean()),gain=float(abs(pred)[mask].mean()/abs(h)[mask].mean()),direction=float((pred[mask]*h[mask]>0).mean()))
 return z
def run(a,seed):
 dest=D/'B_phase';dest.mkdir(exist_ok=True)
 if (dest/f'{seed}.json').exists():return
 y=np.load(D/'labels.npz')['phase'];gt=torch.from_numpy(y).cuda()
 torch.manual_seed(seed)
 m=model('plain').cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.0005,fused=True)
 gen=torch.Generator().manual_seed(seed+122)
 order=torch.randint(193,len(a),(600,24),generator=gen).reshape(-1,8)
 oi=order.cuda();best=-100;hist=[];t=time.time()
 @torch.no_grad()
 def pred(q):
  m.eval()
  return torch.cat([2*m(v.cuda())-1 for v in q.split(8)]).cpu().numpy()
 for n,x in enumerate(inp(a,order.numpy())):
  step=n//3+1
  if n%3==0:opt.zero_grad(set_to_none=True)
  z=gt[oi[n]];v=2*m(x)-1
  loss=((v-z).square()*(1+3*z.abs())).mean()/3;loss.backward()
  if n%3==2:
   opt.step()
   if step%50==0:
    dv=pred(a[159:193]);sc=metrics_phase(dv,y[159:193])
    score=sc['r']-.7*sc['mae']-.5*sc['strong']
    if score>best:state=copy.deepcopy(m.state_dict());best=score;save=dv;at=step
    m.train()
    hist.append(dict(step=step,**sc))
    print(seed,step,round(sc['r'],4),round(sc['direction'],4),round(time.time()-t,1),flush=True)
 m.load_state_dict(state)
 test=pred(a[:159])
 value=metrics_phase(test,y[:159])
 torch.save(state,dest/f'{seed}.pt')
 np.savez(dest/f'{seed}.npz',test=test,dev=save)
 (dest/f'{seed}.json').write_text(json.dumps(dict(dev=hist,best=best,step=at,test=value),indent=2))
 print('test',seed,value,flush=True)
def select():
 z=np.load(D/'labels.npz')
 res={}
 for kind in ['B_phase','B_dual']:
  def load(split):
   v=np.mean([np.load(D/kind/f'{seed}.npz')[split] for seed in seeds],axis=0)
   return v if v.ndim==2 else v[...,1]
  res[kind]={'dev':metrics_phase(load('dev'),z['phase'][159:193]),'test':metrics_phase(load('test'),z['phase'][:159])}
  a=res[kind]['dev'];res[kind]['score']=a['r']-.7*a['mae']-.5*a['strong']
 res['choice']=max(res,key=lambda k:res[k]['score'])
 (D/'direction.json').write_text(json.dumps(res,indent=2))
 print(res)
if __name__=='__main__':
 gp.raw=C/'B20';a=gp.prep(336,len(ix))
 for seed in seeds:run(a,seed)
 select()
