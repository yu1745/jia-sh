from follow_fit import *
@torch.inference_mode()
def decode():
 for n in ['resnet','k6_space']:
  f=E/f'long_{n}.npy'
  if not f.exists():continue
  x=torch.from_numpy(np.load(f)).cuda()
  m=initial(n)
  out={}
  for mode in ['old']+types:
   if mode!='old':
    ck=E/f'{n}_{mode}.pt'
    if not ck.exists():continue
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
   out[mode]=pred(m,x.flatten(0,1)).reshape(*x.shape[:2],240,12).cpu().numpy()
  np.savez(E/f'long_{n}_old.npz',**out)
  print(n,x.shape,list(out),flush=True)
if __name__=='__main__':decode()
