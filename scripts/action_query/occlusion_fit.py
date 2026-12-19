from knee_features import model,batches
from occlusion_data import dest,store,torch,np
from train import evaluate
import time,json
def dataset(ids):
 x=torch.empty((4,len(ids)*12,10,336,768),dtype=torch.float16)
 ys=[];tags=[];bottom=[]
 for n,i in enumerate(ids):
  path=store/f'{i}.npz'
  for _ in range(600):
   if path.exists():break
   time.sleep(1)
  with np.load(path) as a:
   x[:,12*n:12*n+12].copy_(torch.from_numpy(a['z']))
   f=a['frame'];span=np.ptp(f[:,:,0],axis=1)
   y=np.stack([a[t] for t in ['original','original','modified','modified']])
   y[:,:,0]=np.clip(span/80,0,1)*np.clip((span-12)/12,0,1)
   y[:,:,1]=np.clip((y[:,:,1]-.14)/.86,0,1)
   ys.append(y);tags.extend(a['tags']);bottom.extend(a['bottom'])
 return x,torch.tensor(np.concatenate(ys,1),device='cuda',dtype=torch.float32),np.array(tags),np.array(bottom)
def fit(ds,mode):
 x,y=ds[:2]
 m=model(11).cuda()
 if mode=='original':return m
 opt=torch.optim.AdamW(m.parameters(),lr=6e-5,weight_decay=.02,fused=True)
 rng=torch.Generator().manual_seed(307)
 for step in range(160):
  ix=torch.randint(x.shape[1]//2,(5,),generator=rng)
  ids=(ix[:,None]*2+torch.arange(2)).flatten().repeat(2)
  pairs=torch.tensor([[0,1],[2,3],[0,2],[1,3],[0,3],[1,2]])
  v=pairs[torch.randint(6,(5,),generator=rng)].T.repeat_interleave(2,dim=1).flatten()
  if mode=='crop':v=v%2
  t=y[v,ids]
  torch.manual_seed(6000+step)
  opt.zero_grad(set_to_none=True);m.train()
  with torch.autocast('cuda',dtype=torch.bfloat16):p=m(x[v,ids].cuda())
  err=p-t
  loss=err.square().mean()+.5*(err[1::2]-err[::2]).square().mean()
  if mode=='consistent':
   loss=loss+.35*(p[:10,[0,1,3]]-p[10:,[0,1,3]]).square().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if step%80==79:print(mode,step+1,float(loss.detach()),flush=True)
 torch.save(m.state_dict(),dest/f'{mode}.pt')
 return m.eval()
def report(p,y):
 a=p.reshape(4,8,12,4)
 pos=a[:,:,1:6:2,0];neg=a[:,:,:6:2,0]
 return dict(mae=abs(p-y).mean(1).tolist(),recall=(pos>=.35).mean((1,2)).tolist(),fpr=(neg>=.35).mean((1,2)).tolist(),positive=pos.mean((1,2)).tolist(),negative=neg.mean((1,2)).tolist(),arm_shift=abs(p[3]-p[1]).mean(0).tolist(),crop_shift=abs(p[3]-p[2]).mean(0).tolist())
def run():
 torch.set_num_threads(4)
 ds=dataset(range(36));x,y,tags,bottom=dataset(range(48,56));y=y.cpu().numpy()
 ms={k:fit(ds,k) for k in ['original','crop','arms','consistent']}
 pred=evaluate(ms,x.flatten(0,1))
 scores={}
 for k,p in pred.items():
  p=p.reshape(4,96,4);scores[k]=report(p,y)
  print(k,'changed arms + crop',np.round(np.array(scores[k]['mae'])[3],3),'recall',scores[k]['recall'][3],'fpr',scores[k]['fpr'][3],flush=True)
 np.savez(dest/'test.npz',y=y,tags=tags,bottom=bottom,**pred)
 (dest/'metrics.json').write_text(json.dumps(scores,indent=2))
 for key,ranges in dict(korean=[(4,8),(10,14),(22,26)],real=[(38,42)],full2=[(18,22)],red=[(27,31)]).items():
  rows=[]
  for j,batch in enumerate(batches(key)):
   timecode=(np.arange(len(batch))+12*j)*10/30+9.5/30
   if not any((timecode>=l).any() and (timecode<r).any() for l,r in ranges):continue
   p=evaluate(ms,torch.from_numpy(batch))
   rows.append(np.column_stack([timecode,*p.values()]))
  a=np.concatenate(rows)
  np.savetxt(dest/f'{key}.csv',a,delimiter=',',header='center_sec,'+','.join(f'{k}_{name}' for k in ms for name in ['hip','squat','arm','bend']),comments='')
  for l,r in ranges:
   avg=a[(a[:,0]>=l)&(a[:,0]<r),1:].mean(0).reshape(-1,4)
   print(key,l,'hip',avg[:,0].round(3),'squat',avg[:,1].round(3),flush=True)
if __name__=='__main__':run()
