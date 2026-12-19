"""Restrict downstream temporal context at inference. Encoder context stays fixed."""
from roll8_grid import GridRoll,torch,np,dest
from roll8_data import store
import json

@torch.inference_mode()
def run():
 from roll8_grid import pool
 torch.set_num_threads(4)
 x=torch.cat([pool(torch.from_numpy(np.load(store/f'{i}.npz')['z']).cuda()[None]) for i in range(256,288)])
 y=(np.load(dest/'test.npz')['y'][:,:,0]-.5)*50
 rows={}
 for n in (30,10,3,1):
  preds=[]
  for seed in [11,23,37]:
   m=GridRoll()
   m.load_state_dict(torch.load(dest/f'grid{seed}.pt',map_location='cpu',weights_only=True))
   m.cuda().eval()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    f=m.spatial(m.proj(x).flatten(2)).reshape(32,-1,n,128)
    z=m.motion(torch.cat([f,f-f.mean(2,keepdim=True)],3)).reshape(32,30,128)+m.pos
    p=m.head(m.blocks(z.reshape(-1,n,128))).reshape(32,240).float().tanh()
    preds.append(p.cpu().numpy()*25)
  p=np.mean(preds,0)
  rows[n]=round(float(abs(p-y).mean()),3)
 print(rows)
 (dest/'context.json').write_text(json.dumps(rows))

if __name__=='__main__':run()
