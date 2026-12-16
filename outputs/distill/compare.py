from distill import *
D=P/'avatars'
avatars=['01','07','08','02','04']
def paired():
 jobs=json.loads((D/'jobs.json').read_text())
 n=len(jobs)//3
 ok=[i for i in range(n) if all((D/f'{a}_{i}.npy').exists() for a in avatars)]
 for k,a in enumerate(avatars):
  cs=[jobs[(k%3)*n+i] for i in ok]
  x=torch.from_numpy(np.stack([np.load(D/f'{a}_{i}.npy') for i in ok]))
  other=[]
  for c in cs:
   z=np.memmap(D/a/f"{c['id']}.bin",'f',mode='r').reshape(-1,17,3)
   j=z[(np.arange(240)+c['start']-68).clip(0,len(z)-1)]
   other.append((j-j[68,11])@camera(c).T.astype('f'))
  yield a,(x,torch.from_numpy(np.stack(other)),cs)
def metrics(p,q):
 sim=p@q.transpose(1,2)
 dot=sim.diagonal(dim1=1,dim2=2)
 step=torch.arange(p.size(1),device='cuda')[None,:]
 hit=(sim.argmax(2)==step).float()
 near=((sim.argmax(2)-step).abs()<=1).float()
 seq=(p.flatten(1)@q.flatten(1).T).argmax(1)==torch.arange(len(p),device='cuda')
 # Candidate bank contains every teacher time point from every clip in this subset.
 labels=torch.arange(p.shape[0]*p.shape[1],device='cuda')
 pred=torch.cat([(v@q.flatten(0,1).T).argmax(1) for v in p.flatten(0,1).split(512)])
 glob=(pred==labels).float().view(len(p),-1)
 return torch.stack([dot.mean(1),hit.mean(1),near.mean(1),glob.mean(1),seq.float()],1).cpu().numpy()
@torch.no_grad()
def predict(m,old,codec,t,x,y):
 p=[];b=[];q=[];oracle=[]
 for a,j in zip(x.split(8),y.split(8)):
  a=a.cuda();j=j.cuda()
  p.append(encode(m,a))
  z,path=unpack(*old(a.float()/127.5-1)[:2],codec)
  b.append(t(z+path.unsqueeze(2)))
  q.append(t(j)[:,17:42])
  oracle.append(t(j[:,68:168]))
 return tuple(map(torch.cat,[p,b,q,oracle]))
@torch.no_grad()
def run():
 ck=torch.load(R/'student.pt',weights_only=True,map_location='cpu')
 m=student(False);m.load_state_dict(ck['state']);m.eval()
 old=restore(H/'best.pt').eval();codec=teacher_init();t=teacher()
 print('using',ck['step'])
 sets={};report={};values={};outputs={}
 def evaluate_set(k,data):
  x,y,cs=data
  p,b,q,o=predict(m,old,codec,t,x,y)
  values[k]=np.stack([metrics(d,q) for d in (b,p,o)])
  for name,z in [('student',p),('via_pose',b),('target',q)]:outputs[k+name]=z.cpu().numpy()
  print(k,len(cs),values[k].mean(1)[:,:2],flush=True)
  return [c['id'] for c in cs]
 for k,data in paired():ids=evaluate_set(k,data)
 testids=evaluate_set('test',dataset_rgb('test',4))
 keys='cosine exact_time near_time global_exact clip_top1'.split()
 for key in ['seen','unseen']:
  values[key]=np.mean([values[k] for k in (avatars[:3] if key=='seen' else avatars[3:])],axis=0)
 for k,v in values.items():
  report[k]={method:dict(zip(keys,row.tolist())) for method,row in zip(['via_pose','student','clean100'],v.mean(1))}
  if k in ['test','seen','unseen']:
   diff=v[1]-v[0];src=np.array(testids if k=='test' else ids);unique=np.unique(src)
   g=np.array([diff[src==i].sum(0) for i in unique]);count=np.array([(src==i).sum() for i in unique])
   draw=np.random.default_rng(42).integers(len(g),size=(5000,len(g)))
   report[k]['paired95']=dict(zip(keys,np.quantile(g[draw].sum(1)/count[draw].sum(1,keepdims=True),[.025,.975],axis=0).T.tolist()))
 np.savez_compressed(W/'distill'/'predictions.npz',**outputs)
 (R/'results.json').write_text(json.dumps(dict(step=ck['step'],test=len(testids),sources=len(set(testids)),pairs=len(ids),results=report),indent=2))
if __name__=='__main__':run()
