from roll_view_train import heads,folder,grid,torch,np
from knee_features import batches,videos

@torch.inference_mode()
def run():
 torch.set_num_threads(4)
 ms={k:heads(k) for k in ['side','off','view','mix']}
 for key in videos:
  rows=[]
  for batch in batches(key):
   x=grid(torch.from_numpy(batch).cuda())
   rows.append(torch.stack([torch.stack([model(x) for model in ms[tag]]).mean(0)*25 for tag in ms],1).cpu().numpy())
  p=np.concatenate(rows)
  t=(np.arange(len(p))*10+9.5)/30
  np.savetxt(folder/f'{key}.csv',np.column_stack([t,p]),delimiter=',',header='center_sec,'+','.join(ms),comments='')
  print(key,len(t),flush=True)

if __name__=='__main__':run()
