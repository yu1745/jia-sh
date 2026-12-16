"""Load a frozen diagnostic probe. Inputs are ordered 60-step feature sequences, not RGB."""
from probe_train import *
@torch.inference_mode()
def load_probe(name,part,seed,device='cuda'):
 state=torch.load(L/f'{name}_{part}_{seed}.pt',map_location='cpu',weights_only=True)
 m=Probe(state['mu'],state['inv'],part in ('grid','native'))
 if part in ('axial','ordered'):m.feat=Axial(part=='ordered')
 if part=='grid':
  m.space=Grid(state['mu'].numel());m.basis=torch.empty(0)
 if part in ('fresh','adapt'):m.bottleneck=nn.Linear(256,32)
 m.load_state_dict(state,strict=True)
 return m.to(device).eval()
def samples(n,k):
 if k in ['native','grid']:
  if n=='k6_space':return torch.from_numpy(np.stack([np.load(U/f'vj{i}.npy').reshape(60,-1) for i in range(42,46)]))
  return torch.from_numpy(np.load(U/f'{n}_native.npy',mmap_mode='c')[D:D+4])
 if k in ('axial','ordered'):k='map'
 if k in ['pre','map','token','hidden']:return torch.from_numpy(np.load(U/f'{n}_{k}.npy',mmap_mode='c')[D:D+4])
 return data(n,k)[D:D+4]
@torch.inference_mode()
def smoke():
 results={}
 for n in ('resnet','k6_space'):
  for part in ('native','map','pre','hidden','ln','linear','token','grid','fresh','adapt','null','pca32','axial','ordered'):
   path=L/f'{n}_{part}_203.npz'
   if not path.exists():continue
   net=load_probe(n,part,203)
   x=samples(n,part)
   pred=net(x.cuda()).cpu().numpy()
   prev=np.load(path)['pred'][42:46]
   err=np.abs(pred-prev).mean((0,1))
   results[n+'_'+part]=err.tolist()
   print(n,part,err,flush=True)
   assert np.max(err)<.02
 (L/'reload.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':smoke()


