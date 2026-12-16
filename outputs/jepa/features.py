from pathlib import Path
import sys,time,json,hashlib,torch,numpy as np
from torch import nn
import torch.nn.functional as F
J=Path(__file__).resolve().parent;O=J.parent;W=O.parent/'work';P=W/'jepa'
sys.path[:0]=[str(J/'upstream'),str(O/'axes32')]
torch.set_num_threads(4)
def backbone():
 from app.vjepa_2_1.models.vision_transformer import vit_base
 from safetensors.torch import load_file
 f=P/'model.safetensors'
 assert hashlib.sha256(f.read_bytes()).hexdigest()=='e89509a1d64dbd117b17d5c32a1d0b1892d3698d75249e4a001cb490ca7e4017'
 m=vit_base(patch_size=16,img_size=(384,384),num_frames=64,tubelet_size=2,use_sdpa=True,use_SiLU=False,wide_SiLU=True,uniform_power=False,use_rope=True,img_temporal_dim_size=1,interpolate_rope=True,handle_nonsquare_inputs=True)
 m.load_state_dict(load_file(str(f)),strict=True)
 print('loaded',sum(p.numel() for p in m.parameters()),flush=True)
 return m.eval().requires_grad_(False).cuda().bfloat16()
def plan():
 a=np.load(W/'axes32/rgb.npz')
 orig=[c for c in json.loads((O/'pure/plan.json').read_text()) if (W/f"pure/{c['index']}.npy").exists()]
 assert np.array_equal(a['train_ids'],[c['id'] for c in orig])
 old=[dict(c,bank='pure') for c,b in zip(orig,a['dev']) if not b];val=[dict(c,bank='pure') for c,b in zip(orig,a['dev']) if b]
 extra=[dict(c,bank='axes32/extra') for c in json.loads((O/'axes32/extra.json').read_text()) if (W/f"axes32/extra/{c['index']}.npy").exists()]
 jobs=json.loads((O/'distill/full.json').read_text())
 assert np.array_equal(a['test_ids'],[c['id'] for c in jobs])
 assert len(old+extra)==1764 and len(val)==42 and len(jobs)==65
 assert not set(c['id'] for c in old+extra)&set(c['id'] for c in val+jobs)
 return {'train':old+extra,'dev':val,**{k:[dict(c,bank=k) for c in jobs] for k in ['full','full02','full04']}}
def frames(c):
 k=c['bank']
 if k=='full':
  a=np.load(W/f"distill/full/{c['id']}.npy").reshape(60,192,112,4,3).transpose(0,3,1,2,4).reshape(240,192,112,3)
 else:
  file=W/f"pure/held/{c['id']}_{k[-2:]}.npy" if k.startswith('full') else W/k/f"{c['index']}.npy"
  a=np.pad(np.load(file),((0,0),(0,0),(2,2),(0,0)),constant_values=127)
 return a.reshape(4,60,192,112,3)
@torch.no_grad()
def extract():
 from concurrent.futures import ThreadPoolExecutor
 m=backbone()
 mean=torch.tensor([.485,.456,.406],device='cuda');std=torch.tensor([.229,.224,.225],device='cuda')
 buf=torch.zeros(4,60,192,112,3,dtype=torch.uint8,device='cuda')
 @torch.autocast('cuda',dtype=torch.bfloat16)
 def forward():
  z=m(((buf.float()/255-mean)/std).permute(0,4,1,2,3).bfloat16())
  return z.view(60,2,84,768).float().mean(1).half()
 for i in range(3):y=forward()
 assert torch.isfinite(y).all()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):y=forward()
 print('peak',torch.cuda.max_memory_allocated()/1e9,flush=True)
 for tag,cs in plan().items():
  t=time.time();dest=P/(tag+'.npy')
  if dest.exists():continue
  out=np.lib.format.open_memmap(P/(tag+'.tmp.npy'),mode='w+',dtype='f2',shape=(len(cs),60,84,768))
  with ThreadPoolExecutor(2) as pool:
   queue={}
   for i in range(len(cs)):
    while i+len(queue)<len(cs) and len(queue)<5:
     j=i+len(queue);queue[j]=pool.submit(frames,cs[j])
    buf.copy_(torch.from_numpy(queue.pop(i).result()))
    graph.replay();out[i]=y.cpu().numpy()
    if i in (0,10) or (i+1)%100==0:print(tag,i+1,round(time.time()-t,2),flush=True)
  out.flush();del out
  (P/(tag+'.tmp.npy')).replace(dest)
  print(tag,'done',len(cs),time.time()-t,flush=True)
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):extract()

