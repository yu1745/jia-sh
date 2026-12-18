from d_train import *
from sklearn.metrics import average_precision_score
p=dest/'overfit_each'
rows=np.array(json.loads((p/'rows.json').read_text()))
y=data['labels'][:,:,13]
n=(abs(y)>=.35).sum(1)
ids=data['ids']
ix=test[n[test]>=20]
assert not set(ids[rows])&set(ids[ix])
print(len(ix),np.unique(ids[ix]),n[ix].sum(),flush=True)
def metrics(h,q):
 a=abs(h)>=.35;b=abs(q)>=.35;c=a&b&(q*h>0)
 return np.round([c.sum()/max(1,b.sum()),c.sum()/a.sum(),2*c.sum()/(a.sum()+b.sum()),average_precision_score(a.ravel(),abs(q).ravel()),abs(q-h)[a].mean(),(b&~a).sum()/(~a).sum()],5).tolist()
report={}
x=read(data['idx'][ix]).cuda()
for tag in ['base','multi','hip']:
 m=ActionOnly()
 m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt' if tag=='base' else p/f'{tag}.pt',map_location='cpu',weights_only=True))
 m.cuda().eval()
 with torch.no_grad():pred=torch.cat([m(v)[:,:,13] for v in x.split(8)]).cpu().numpy()
 report[tag]=metrics(y[ix],pred)
 print(tag,report[tag],flush=True)
 np.save(p/f'{tag}_held.npy',pred)
x=read(data['idx'][rows]).cuda();g=torch.tensor(y[rows],device='cuda')
folds=np.random.default_rng(42).permutation(16).reshape(4,4)
oof=np.zeros_like(y[rows])
stats=torch.load(J/'probe/k6_space_grid_203.pt',map_location='cpu',weights_only=True)
for f,hold in enumerate(folds):
 trn=np.setdiff1d(np.arange(16),hold)
 torch.manual_seed(234)
 m=ActionOnly().cuda().eval()
 m.mean.copy_(stats['mu']);m.inv.copy_(stats['inv'])
 opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=0,fused=True)
 xx=x[trn];gt=g[trn]
 for step in range(300):
  opt.zero_grad(set_to_none=True)
  q=m(xx)[:,:,13]
  loss=((q-gt).square()*(1+3*gt.abs())).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step()
  if step==199:opt.param_groups[0]['lr']*=.45
 with torch.no_grad():
  oof[hold]=m(x[hold])[:,:,13].cpu().numpy()
  trainpred=m(xx)[:,:,13].cpu().numpy()
 report[str(f)]=dict(train=metrics(y[rows][trn],trainpred),test=metrics(y[rows][hold],oof[hold]))
 print(f,report[str(f)],flush=True)
report['oof']=metrics(y[rows],oof)
print(report['oof'])
np.savez(p/'split.npz',oof=oof,truth=y[rows],rows=rows,folds=folds,external=ix)
(p/'holdout.json').write_text(json.dumps(report,indent=2))
