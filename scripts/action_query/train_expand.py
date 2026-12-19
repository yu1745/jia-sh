from train import torch,train
from expand import g,plan,out,cache,base,train_end,dev_end,np,json
import time
if __name__=='__main__':
 torch.set_num_threads(5)
 jobs=plan()
 assert jobs==json.loads((out/'plan.json').read_text())
 y=np.array([r['y'] for r in jobs],'f')
 ds=torch.empty((len(y),10,336,768),dtype=torch.float16)
 for i in range(len(y)//12):
  f=(g.cache if i<base//12 else cache)/f'{i}.npy'
  for _ in range(300):
   if f.exists():break
   time.sleep(1)
  ds[i*12:i*12+12].copy_(torch.from_numpy(np.load(f)))
  if i%50==0:print('load',i,flush=True)
 long='--long' in g.sys.argv
 if long:
  for _ in range(300):
   if (out/'small/history37.json').exists():break
   time.sleep(1)
  assert (out/'small/history37.json').exists()
 for seed in [11,23,37]:
  for folder,n,models in ([(out/'long',train_end,'AD')] if long else [(out,train_end,'ABCD'),(out/'small',base,'AD')]):
   folder.mkdir(exist_ok=True)
   if (folder/f'history{seed}.json').exists():continue
   print(seed,n,models,flush=True)
   train(ds,y,seed,out=folder,models=models,ntrain=n,dev_start=train_end,dev_end=dev_end,combo=True,steps=1200 if long else 400)
