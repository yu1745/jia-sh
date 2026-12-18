from d_train import *
from sklearn.metrics import average_precision_score
path=HERE/'remix4096';folder=CACHE/'remix4096'
base=np.array(json.loads((dest/'overfit_each/rows.json').read_text()))
t=data['labels'][:,:,13]
mask=(abs(t[test])>=.35).sum(1)>=20
assert mask.sum()==24 and len(test)==159
assert not set(data['ids'][test])&set(data['ids'][base])
def metrics(p,h):
 a=abs(h)>=.35;b=abs(p)>=.35;c=a&b&(p*h>0)
 return dict(precision=float(c.sum()/max(1,b.sum())),recall=float(c.sum()/a.sum()),f1=float(2*c.sum()/(a.sum()+b.sum())),ap=float(average_precision_score(a.ravel(),abs(p).ravel())),mae=float(abs(p-h)[a].mean()),fp=float((b&~a).sum()/(~a).sum()))
def order(seed,n,size,steps):
 rng=np.random.default_rng(seed)
 return np.concatenate([rng.permutation(n) for _ in range(steps*size//n+1)])[:steps*size].reshape(steps,size)
@torch.no_grad()
def infer(m,x):
 return torch.cat([m(v.cuda())[:,:,13].cpu() for v in x.split(8)]).numpy()
def run():
 x0=read(data['idx'][base]);xt=read(data['idx'][test]);xd=read(data['idx'][dev])
 allx=torch.empty((4096,*x0.shape[1:]),dtype=x0.dtype)
 syn=np.load(folder/'labels.npy')
 x=torch.empty((16,*x0.shape[1:]),dtype=x0.dtype,pin_memory=True)
 loaded=0
 for n in [256,1024,4096]:
  if n:
   while not (folder/f'{n-1}.npy').exists():time.sleep(5)
  for i in range(loaded,n):
   f=np.load(folder/f'{i}.npy')
   assert np.allclose(np.load(folder/f'{i}.npz')['y'],syn[i],atol=.00001)
   allx[i].copy_(torch.from_numpy(f))
  loaded=n
  for k,steps in ([(8,300),(16,300)]+([(8,1024),(16,1024)] if n==4096 else [])):
   tag=f'{n}_{k}_{steps}'
   if (path/f'{tag}.json').exists():continue
   torch.manual_seed(234);m=ActionOnly()
   m.load_state_dict(torch.load(HERE/'strict_kpop/best.pt',map_location='cpu',weights_only=True))
   m.mix=torch.tensor(cmix);m.cuda().eval()
   opt=torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=0,fused=True)
   idx=order(356,max(n,1),k,steps);orig=order(424,16,16-k,steps)
   hist=[];start=time.time()
   for j in range(steps):
    if k:torch.index_select(allx,0,torch.from_numpy(idx[j]),out=x[:k])
    if k<16:torch.index_select(x0,0,torch.from_numpy(orig[j]),out=x[k:])
    gt=torch.from_numpy(np.concatenate([syn[idx[j]],t[base[orig[j]]]])).cuda()
    opt.zero_grad(set_to_none=True)
    q=m(x.cuda())[:,:,13];loss=((q-gt).square()*(1+3*gt.abs())).mean()
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    if j+1==steps*2//3:opt.param_groups[0]['lr']*=.45
    if j%50==49:
     hist.append(dict(step=j+1,loss=loss.item(),dev=metrics(infer(m,xd),t[dev])))
     print(tag,j+1,round(loss.item(),5),round(time.time()-start,1),flush=True)
   pred=infer(m,xt)
   r=dict(tag=tag,full=metrics(pred,t[test]),strong=metrics(pred[mask],t[test][mask]),history=hist)
   if n:r['train']=metrics(infer(m,allx[:min(64,n)]),syn[:min(n,64)])
   torch.save(m.state_dict(),path/f'{tag}.pt')
   np.save(path/f'{tag}.npy',pred)
   (path/f'{tag}.json').write_text(json.dumps(r,indent=2))
   print('finish',tag,r['full'],r['strong'],flush=True)
if __name__=='__main__':run()
