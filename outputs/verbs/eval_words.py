from learn import *
def cluster(f,k):
 c=f[torch.randperm(len(f),device='cuda')[:k]]
 for _ in range(32):
  idx=torch.cat([(v@c.T).argmax(1) for v in f.split(8192)])
  v=torch.zeros_like(c).index_add_(0,idx,f)
  c=F.normalize(torch.where(v.norm(dim=1,keepdim=True)>0,v,c),dim=1)
 return c
def variants(x,mode):
 a=view(x,torch.full((len(x),),59.5,device=x.device),mode)
 if mode=='reverse':a=a.flip(1)
 if mode=='arm':
  a=a.clone()
  for i in [7,8,9,10]:
   p=a[:,:,i]-a[:,:,5+(i-7)%2];a[:,:,i]-=.55*(p-p.mean(1,True))
 if mode=='duration':
  t=torch.linspace(-1,1,24,device=a.device)
  a=F.grid_sample(a.permute(0,3,1,2),torch.stack([torch.linspace(-1,1,17,device=a.device).expand(24,17),t[:,None].expand(24,17)*1.6],2).expand(len(a),24,17,2),align_corners=True,padding_mode='border').permute(0,2,3,1)
 return a
def retrieval(fn,x,c=None):
 torch.manual_seed(249)
 def get(mode):return torch.cat([fn(variants(v,mode)) for v in x.split(384)])
 a=get('clean')
 b=get('reverse')
 labels=torch.arange(len(a),device=a.device)
 stats={}
 for mode in ['amp','arm','slow','fast','duration','rhythm','body','noise','reverse']:
  f=get(mode)
  sim=f@a.T
  row={'top1':(sim.argmax(1)==labels).float().mean().item(),'cos':sim.diag().mean().item(),'ahead_reverse':(sim.diag()>(f*b).sum(1)).float().mean().item()}
  if c is not None:row['same_word']=((a@c.T).argmax(1)==(f@c.T).argmax(1)).float().mean().item()
  stats[mode]=row
 return stats
def vectors(net,x):
 rows=[]
 for a in x.split(384):
  rows.append(torch.stack([net(view(a,torch.full((len(a),),t+.5,device='cuda'),'clean')) for t in (23,41,59,77,95)],1))
 return torch.cat(rows).flatten(0,1)
def addresses(split):
 ids=np.load(D/(split+'_ids.npy'))
 q=np.repeat(ids,5,0);q[:,1]+=np.tile([0,18,36,54,72],len(ids))
 return q
@torch.inference_mode()
def main():
 torch.manual_seed(993)
 net=Net().cuda().eval()
 net.load_state_dict(torch.load(H/'encoder3600.pt',weights_only=True))
 x=bank('train');f=vectors(net,x);del x
 print('train',f.shape,flush=True)
 x=bank('test');z=vectors(net,x)
 tr=addresses('train');te=addresses('test')
 report={};books={}
 for k in [64,256,1024]:
  c=cluster(f,k);books[k]=c.cpu()
  lab=torch.cat([(v@c.T).argmax(1) for v in f.split(4096)]).cpu().numpy()
  confidence,i=(z@c.T).max(1);i=i.cpu().numpy()
  spread=np.bincount(np.unique(lab+tr[:,0]*k)%k,minlength=k)
  tspread=np.bincount(np.unique(i+te[:,0]*k)%k,minlength=k)
  p=np.bincount(lab,minlength=k)/len(lab);p=p[p>0]
  report[str(k)]=dict(used=len(p),perplexity=float(np.exp(-(p*np.log(p)).sum())),median_train_vmd=float(np.median(spread)),median_test_vmd=float(np.median(tspread)),eligible=int((tspread>=12).sum()),retrieval=retrieval(net,x,c))
  np.savez_compressed(H/f'words{k}.npz',train=tr,train_word=lab,test=te,test_word=i,score=confidence.cpu().numpy())
  print(k,report[str(k)],flush=True)
 torch.save(books,H/'books.pt')
 net.load_state_dict(torch.load(H/'initial.pt',weights_only=True))
 report['untrained']=retrieval(net,x)
 report['trajectory']=retrieval(lambda a:F.normalize(signal(a).flatten(1)),x)
 (H/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
