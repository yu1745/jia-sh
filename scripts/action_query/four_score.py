from four_video import cache,folder,videos
from train import QueryNet,torch,np,out
import sys
def load(seed,version):
 m=QueryNet(True,4)
 path=out.parent/'v2'/'long'/f'D{seed}.pt' if version=='old' else folder/f'{version}{seed}.pt'
 sd=torch.load(path,map_location='cpu',weights_only=True)
 for k in ('q','head.1.weight','head.1.bias'):sd[k]=sd[k][:4]
 m.load_state_dict(sd)
 return m
@torch.inference_mode()
def score():
 global folder
 torch.set_num_threads(4)
 modes=['old'] if '--early' in sys.argv else ['old','new']
 if '--natural' in sys.argv:
  folder=folder.parent/'natural'
  modes=['new']
 ensemble={mode:[load(s,mode).eval().cuda() for s in (11,23,37)] for mode in modes}
 for name in videos:
  d=cache/name
  if not (d/'done').exists():
   if '--early' in sys.argv:continue
   raise RuntimeError(name)
  by={mode:[] for mode in modes}
  for i in range(int((d/'done').read_text())):
   z=torch.from_numpy(np.load(d/f'{i}.npy')).cuda()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    for mode,ms in ensemble.items():by[mode].append(torch.stack([m(z) for m in ms]).mean(0).cpu().numpy())
  for mode in modes:
   p=np.concatenate(by[mode]);t=(np.arange(len(p))*10+9.5)/30
   np.savetxt(folder/f'{name}_{mode}.csv',np.column_stack([t,p]),delimiter=',',header='center_sec,hip,squat,arm,bend',comments='')
   print(name,mode,p.mean(0).round(3),(p>=.25).mean(0).round(3),flush=True)
   if name in ('red','portrait'):print('hold',p[(t>=26)&(t<34)].mean(0).round(3),'29s',p[86].round(3))
if __name__=='__main__':score()
