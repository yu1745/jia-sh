from common import *
import collections
def signatures(a,starts):
 # 13 samples across 90 frames of local 3D joints, sensitive to trajectory phase
 x=a[np.asarray(starts)[:,None]+np.arange(0,91,7)]
 x=x-x[:,:,11:13].mean(2,keepdims=True)
 x=x[:,:,[0,5,6,7,8,9,10,11,12,13,14,15,16]].copy()
 x-=x.mean(1,keepdims=True)
 return x
def check(part,n,against):
 rows=[c for i in range(n) for c in manifest(shard(part,i))]
 q=np.concatenate([signatures(np.memmap(P/'motion'/f"{r['id']}.bin",'f',mode='r').reshape(-1,17,3),[r['start']]) for r in rows])
 qm=q[:,:,[0,2,1,4,3,6,5,8,7,10,9,12,11]].copy()
 qm[:,:,:,0]*=-1
 query=F.normalize(torch.from_numpy(np.concatenate([q,qm])).cuda().flatten(1)).half()
 best=np.zeros(len(rows));ids=np.zeros(len(rows),'i')
 bank=[];ref=[]
 def compare():
  if not bank:return
  g=F.normalize(torch.from_numpy(np.concatenate(bank)).cuda().flatten(1)).half()
  sim=(query@g.T).view(2,len(rows),-1).amax(0)
  v,k=sim.max(1);v=v.cpu().numpy();k=k.cpu().numpy()
  mask=v>best
  ids[mask]=np.asarray(ref)[k[mask]]
  best[mask]=v[mask]
  bank.clear();ref.clear()
 for f in against:
  a=np.memmap(f,'f',mode='r').reshape(-1,17,3)
  starts=np.arange(0,len(a)-99,5)
  if not len(starts):continue
  bank.append(signatures(a,starts));ref.extend([int(f.stem)]*len(starts))
  if len(ref)>6400:compare()
 compare()
 data=[dict(clip=i,id=r['id'],start=r['start'],similarity=round(float(best[i]),5),nearest=int(ids[i])) for i,r in enumerate(rows)]
 (H/(part+'_overlap.json')).write_text(json.dumps(data))
 print(part,len(rows),np.quantile(best,[.5,.9,.95,.99,1]),collections.Counter((r['id'],r['nearest']) for r in data if r['similarity']>.92),flush=True)
if __name__=='__main__':
 sources=json.loads((H/'sources.json').read_text())
 train=list((W/'scale10k').glob('*.bin'))+[P/'motion'/f"{r['id']}.bin" for r in sources if r['role']=='train']
 check('dev',3,train)
 check('test',4,train+[P/'motion'/f"{r['id']}.bin" for r in sources if r['role']=='dev'])
