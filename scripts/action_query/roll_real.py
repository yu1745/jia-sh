from action_cache_paths import action_cache
from roll_train import RollNet,torch,QueryNet,dest,np,seeds,batches
from knee_features import videos
from roll_spatial import Spatial,grid,d
@torch.inference_mode()
def run():
 torch.set_num_threads(4)
 models=[]
 spatial=[]
 for s in seeds:
  head=Spatial()
  head.load_state_dict(torch.load(dest/f'C{s}.pt',map_location='cpu',weights_only=True))
  spatial.append(head.cuda().eval())
 def angles(x):
  f=grid(x)
  return torch.stack([head(f) for head in spatial]).mean(0).cpu().numpy()*25
 neutral=[]
 for i in range(48,56):
  with np.load(action_cache('natural_scene')/f'{i}.npz') as f:
   neutral.append(angles(torch.from_numpy(f['z']).cuda()))
 np.save(dest/'neutral.npy',neutral)
 print('zero roll MAE',abs(np.array(neutral)).mean(),flush=True)
 for k in 'AB':
  group=[]
  for s in seeds:
   m=RollNet() if k=='B' else QueryNet(True,4)
   m.load_state_dict(torch.load(dest/f'{k}{s}.pt',map_location='cpu',weights_only=True))
   group.append(m.eval().cuda())
  models.append(group)
 for key in ['full2','red','korean','real','black','full1','portrait']:
  result=[[],[]]
  extra=[]
  for batch in batches(key):
   x=torch.from_numpy(batch).cuda()
   extra.append(angles(x))
   with torch.autocast('cuda',dtype=torch.bfloat16):
    for group,rows in zip(models,result):rows.append(torch.stack([m(x) for m in group]).mean(0).cpu().numpy())
  a,b=[np.concatenate(rows) for rows in result]
  t=(np.arange(len(a))*10+9.5)/30
  for k,p in zip('AB',[a,b]):
   np.savetxt(dest/f'{key}_{k}.csv',np.column_stack([t,p[:,:4]]),delimiter=',',header='center_sec,hip,squat,arm,bend',comments='')
  v=(b[:,4]-.5)*50
  np.savetxt(dest/f'{key}_C.csv',np.column_stack([t,np.concatenate(extra)]),delimiter=',',header='center_sec,roll_deg',comments='')
  np.savetxt(dest/f'{key}_roll.csv',np.column_stack([t,v]),delimiter=',',header='center_sec,roll_deg',comments='')
  print(key,'change',abs(a-b[:,:4]).mean(0).round(3),'roll percentiles',np.percentile(v,[5,50,95]).round(2),flush=True)
if __name__=='__main__':run()
