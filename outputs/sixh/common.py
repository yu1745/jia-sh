from pathlib import Path
import sys,os,math,json,time,csv,random
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'sixh'
sys.path.insert(0,str(H.parent/'scale10k'))
import train as base
from train import torch,nn,F,np,TokenVideo,unpack,load,atomic,cols,SHAPE,local,center,camera
def target(c):
 if c['id']<10000:return old_target(c)
 j=(np.memmap(P/'motion'/f"{c['id']}.bin",'f',mode='r').reshape(-1,17,3)[c['start']:c['start']+100]-np.asarray(c['delta']))@camera(c).T+[-c['offset'],-c['height'],c['distance']]
 p=np.arctan2(c['aim']-c['height'],c['distance'])
 co,si=np.cos(p),np.sin(p)
 v=j@np.array([[1,0,0],[0,co,si],[0,-si,co]])
 u=.5+v[:,:,:2]*[16/9,-1]/(v[:,:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
 return j,(u*[108,192]+[2,0])/[112,192]
old_target=base.target;base.target=target
def shard(folder,i):
 return (W/'scale10k' if folder=='old' else P/folder)/f's{i:03}'
def manifest(s):return json.loads(s.with_suffix('.json').read_text())['jobs']
def batches(plan,steps,seed):
 rng=np.random.default_rng(seed)
 sizes=dict(old=100,train=140,extra=120,travel=160,diverse=160)
 items=[(part,i) for part,n in plan.items() for i in (range(n) if n>=0 else range(sizes[part]+n,sizes[part]))]
 assert len(items)%2==0
 while True:
  rng.shuffle(items)
  for i in range(0,len(items),2):
   for batch in rng.permutation(200).reshape(25,8):
    yield items[i:i+2],batch
from concurrent.futures import ThreadPoolExecutor
class Reader(base.Reader):
 def __init__(self):
  super().__init__()
  self.decoders=ThreadPoolExecutor(4)
  self.cache={}
  self.bytes=0
 def read(self,t,ids,ix):
  import packed
  k=t%3
  self.done[k].synchronize()
  for old in list(self.parts):
   if old not in ids:del self.parts[old]
  for num in ids:
   if num not in self.parts:
    s=shard(*num)
    if num not in self.labels:
     records=manifest(s)
     assert not any(c['id'] in (11,12,15) for c in records)
     f=P/'packed'/f'{num[0]}{num[1]:03}.pt'
     self.labels[num]=torch.load(f,map_location='cpu',weights_only=True) if f.exists() else base.labels(records)
     if getattr(self,'view',False):
      camera_targets=torch.from_numpy(np.load(f.with_suffix('.view.npy')))
      self.labels[num]=(*self.labels[num],camera_targets)
    if num not in self.cache:
     blocks=packed.read(*num)
     self.cache[num]=blocks
     self.bytes+=sum(b.nbytes for b in blocks)
     while self.bytes>41*1024**3:
      discard=self.cache.pop(next(iter(self.cache)))
      self.bytes-=sum(b.nbytes for b in discard)
    self.parts[num]=self.cache[num]
  out=self.buffers[k].numpy()
  refs=[];work=[]
  for i,j in enumerate(ix):
   num=ids[j//100]
   work.append(self.decoders.submit(packed.decode,self.parts[num][j%100],out[i]))
   refs.append([v[j%100] for v in self.labels[num]])
  for job in work:job.result()
  return self.buffers[k],tuple(torch.stack(v) for v in zip(*refs))
 def iterate(self,plan,start,steps,seed):
  futures={}
  for t,(pair,ix) in enumerate(batches(plan,steps,seed)):
   if t<start:continue
   if t>=steps:break
   futures[t]=self.pool.submit(self.read,t,pair,ix)
   if len(futures)>=3:
    n=min(futures)
    yield n,futures.pop(n).result()
  for n,f in futures.items():yield n,f.result()
def dataset(part,count):
 result=[]
 for i in range(count):
  s=shard(part,i)
  cs=manifest(s)
  j,c,u=base.labels(cs)
  x=torch.from_numpy(np.load(s.with_suffix('.npy')))
  excluded=set(json.loads((H/'exclude.json').read_text())[part])
  ix=[k for k,r in enumerate(cs) if r['id'] not in excluded]
  x,j,c,u=[a[ix] for a in (x,j,c,u)]
  cs=[cs[k] for k in ix]
  result.append((x,j,c,u,[v['id'] for v in cs]))
 return result
swap=[0,2,1,3,4,6,5,8,7,10,9,12,11,14,13,16,15]
def flipj(j):return j[:,:,swap]*j.new_tensor([-1.,1.,1.])
def lossvec(a,b,hm,j,c,u,teacher):
 pose,tr=unpack(a,b,teacher)
 z=teacher.encode(j.reshape(len(j),25,204))
 dj=pose-j;dc=tr-c
 grid=teacher.grid
 gt=u.reshape(-1,17,1,2)
 w=(-((gt-grid)*teacher.scale).square().sum(-1)/.85).softmax(-1)
 heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
 loss=8*dj.abs().mean()+10*dj.diff(dim=1).abs().mean()+2*(a-z).abs().mean()+.19*heat+3*dc.abs().mean()+5*dc.diff(dim=1).abs().mean()
 return loss,pose,tr,z
def teacher_init():
 t=load('joint','cuda').requires_grad_(False)
 t.grid=torch.cartesian_prod((torch.arange(24)+.5)/24,(torch.arange(14)+.5)/14).flip(1).cuda()
 t.scale=torch.tensor([14.,24.],device='cuda')
 return t
@torch.no_grad()
def evaluate(m,dataset,teacher,tta=False,limit=None):
 m.eval()
 allscores=[];ids=[]
 for x,j,c,u,keys in dataset:
  for i in range(0,len(j),8):
   if limit and len(ids)>=limit:break
   xx,jj,cc,uu=[v[i:i+8].cuda(non_blocking=True) for v in (x,j,c,u)]
   xx=xx.float()/127.5-1
   a,b,hm=m(xx)
   if tta:
    af,bf,hf=m(xx.flip(3))
    pf,tf=unpack(af,bf,teacher)
    a=.5*(a+teacher.encode(flipj(pf).reshape(len(a),25,204)))
    b=.5*(b+(bf.reshape(len(b),100,3)*bf.new_tensor([-1.,1.,1.])).reshape_as(b))
    hm=.5*(hm+hf[:,swap].view(-1,17,24,14).flip(3).flatten(2))
   loss,pose,tr,z=lossvec(a,b,hm,jj,cc,uu,teacher)
   d=(tr-cc).abs()*1000
   e=(pose-jj).norm(dim=-1).mean((1,2))*1000
   vel=(torch.diff(tr-cc,dim=1)*30).abs().mean((1,2))
   t=torch.column_stack(((a-z).abs().mean((1,2)),e,d.mean(1),d.mean((1,2)),vel,tr[:,:,2].abs().mean(1)*1000,cc[:,:,2].abs().mean(1)*1000,loss.expand(len(e))))
   allscores.append(t);ids.extend(keys[i:i+8])
 scores=torch.cat(allscores).cpu().numpy()
 m.train()
 return dict(zip((cols+' loss').split(),map(float,scores.mean(0)))),scores,ids
def restore(path):
 ck=torch.load(path,map_location='cpu',weights_only=True)
 if ck.get('arch','base')=='base':model=TokenVideo((512,8,8))
 else:
  from model import NewModel
  model=NewModel(ck['arch'])
 model.load_state_dict(ck['state'])
 model.cuda();model.stem.to(memory_format=torch.channels_last);model.visual.to(memory_format=torch.channels_last)
 return model
if __name__=='__main__':
 torch.set_num_threads(3)
 teacher=teacher_init()
 dev=dataset('dev',3)
 model=restore(H.parent/'scale10k/m26.pt')
 for mode in [False,True]:
  metrics,s,ids=evaluate(model,dev,teacher,mode)
  print(mode,len(set(ids)),metrics,flush=True)
  name='baseline'+('_tta' if mode else '')
  atomic(H/(name+'.json'),metrics)
  np.savez(P/(name+'.npz'),metrics=s,ids=ids)




