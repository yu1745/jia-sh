from action_cache_paths import action_cache
from train import torch,QueryNet,np
from four_video import cache as real,videos
from expand import g,cache,base
d=action_cache('knee')
d.mkdir(exist_ok=True)
seeds=(11,23,37)
src=g.out.parent/'natural'
def model(s):
 m=QueryNet(True,4)
 m.load_state_dict(torch.load(src/f'new{s}.pt',map_location='cpu',weights_only=True))
 return m.eval()
def batches(key):
 if key=='synthetic':
  for i in range(320):
   yield np.load((g.cache if i<base//12 else cache)/f'{i}.npy')
  for i in range(56):
   with np.load(action_cache('natural_scene')/f'{i}.npz') as f:
    yield from f['z']
 else:
  folder=real/key
  for i in range(int((folder/'done').read_text())):yield np.load(folder/f'{i}.npy')
@torch.inference_mode()
def extract():
 torch.set_num_threads(4)
 heads=[model(s).cuda() for s in seeds]
 values=[]
 def save(m,inputs,out):values.append(out.view(-1,4,256)[:,1].float())
 for h in heads:h.head[0].register_forward_hook(save)
 for key in ['synthetic','full2','red','portrait','korean','real','black','full1']:
  if (d/f'{key}.npz').exists():continue
  rows=[];pred=[]
  for batch in batches(key):
   values.clear()
   x=torch.from_numpy(batch).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred.append(torch.stack([m(x)[:,1] for m in heads]).cpu().numpy())
   rows.append(torch.stack(values).cpu().numpy())
  np.savez(d/f'{key}.npz',x=np.concatenate(rows,1),p=np.concatenate(pred,1))
  print(key,len(rows),flush=True)
if __name__=='__main__':extract()
