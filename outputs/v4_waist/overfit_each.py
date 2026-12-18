from d_train import *
out=dest/'overfit_each';out.mkdir(exist_ok=True)
y=targets()[0]
n=(abs(y[:,:,13])>=.35).sum(1)
def select(pool):
 rows={}
 for i in pool[np.argsort(-n[pool],kind='stable')]:
  rows.setdefault(int(data['ids'][i]),int(i))
  if len(rows)==16:break
 return np.array(list(rows.values()))
rows=select(np.flatnonzero(ok[:1196]))
assert not set(data['ids'][rows])&set(data['ids'][test])
x=read(data['idx'][rows]).cuda();g=torch.tensor(y[rows],device='cuda')
tx=read(data['idx'][test]);t=y[test,:,13]
print(rows,n[rows],n[rows].sum(),flush=True)
(out/'rows.json').write_text(json.dumps(rows.tolist()))
def stats(p,h):
 a=abs(h)>=.35;b=abs(p)>=.35
 c=a&b&(p*h>0)
 tp=int(c.sum());fp=int(b.sum())-tp;fn=int(a.sum())-tp
 return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),mae=float(abs(p-h)[a].mean()),amplitude=float(abs(p[a]).mean()),wrong_sign=int((a&b&~c).sum()))
@torch.no_grad()
def held(m):
 return stats(torch.cat([m(v.cuda())[:,:,13].cpu() for v in tx.split(12)]).numpy(),t)
def train(tag):
 torch.manual_seed(234)
 m=ActionOnly()
 m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt',map_location='cpu',weights_only=True))
 m.mix=torch.tensor(cmix);m.cuda().eval()
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=0,fused=True)
 log=[];best=-1;passes=0;start=time.time()
 truth=g[:,:,13].cpu().numpy()
 for step in range(2001):
  opt.zero_grad(set_to_none=True)
  q=m(x)
  if tag=='multi':loss=objective_only(q,g)
  else:loss=((q[:,:,13]-g[:,:,13]).square()*(1+3*g[:,:,13].abs())).mean()
  if step%10==0:
   p=q[:,:,13].detach().cpu().numpy()
   r=stats(p,truth);r.update(step=step,loss=loss.item())
   if step==0:r['initial_test']=held(m)
   log.append(r)
   score=min(min(w['precision'],w['recall']) for w in [stats(u,v) for u,v in zip(p,truth)])
   if score>best:
    best=score;state=copy.deepcopy(m.state_dict());br=r;bp=p.copy()
   passes=passes+1 if score>=.95 else 0
   if step%100==0 or passes==1:print(tag,step,r,round(time.time()-start,1),flush=True)
   if passes>=2 or step==2000:break
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step()
  if step+1 in [200,600,1200,1700]:opt.param_groups[0]['lr']*=.45
 m.load_state_dict(state);res=dict(best=br,held=held(m),log=log)
 print('done',tag,br,res['held'],flush=True)
 torch.save(state,out/f'{tag}.pt')
 np.savez(out/f'{tag}.npz',rows=rows,pred=bp,truth=truth)
 (out/f'{tag}.json').write_text(json.dumps(res,indent=2))
for tag in ['multi','hip']:train(tag)
