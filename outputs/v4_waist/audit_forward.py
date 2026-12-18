"""Inference-only parity check, no training or weight writes."""
from pathlib import Path
import numpy as np,sys,json,torch
here=Path(__file__).resolve().parent
r=here.parents[1];sys.path.insert(0,str(r/'checkpoint'))
import reproduce
from features import backbone
from safetensors.torch import load_file
@torch.inference_mode()
def run():
 enc=backbone()
 enc.blocks[8:].float();enc.norms_block[-1].float()
 enc.load_state_dict(load_file(str(reproduce.W/'jepa/model.safetensors')),strict=True)
 enc.eval()
 rgb=np.load(reproduce.W/'jepa/fail_81.npy')
 saved=[]
 handle=enc.norms_block[-1].register_forward_hook(lambda m,a,o:saved.append(o.detach().clone()))
 f=reproduce.features_rgb(enc,rgb)
 handle.remove()
 z=saved[-1].reshape(120,336,768)
 # Independent reference, select the raw frames in chronological pairs BEFORE calling upstream forward.
 starts=(np.arange(12)[:,None]//6)*120+(np.arange(12)[:,None]%6)*2+np.arange(10)[None,:]*12
 take=np.stack([starts,starts+1],axis=2).reshape(12,20)
 assert np.array_equal(np.sort(take.ravel()),np.arange(240))
 x=torch.from_numpy(rgb[take]).cuda().float()/255
 x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  ref=enc(x).reshape_as(z)
 restore=torch.tensor(np.argsort(starts.flatten()),device='cuda')
 q=ref.index_select(0,restore).reshape(60,2,12,2,7,2,768).mean((1,3,5)).half().reshape_as(f)
 print('forward',float(torch.nn.functional.cosine_similarity(z.float(),ref.float(),dim=-1).mean()),float(abs(z-ref).mean()),float(abs(z-ref).max()),flush=True)
 print('restore',float(torch.nn.functional.cosine_similarity(q.float(),f.float(),dim=-1).mean()),float(abs(q-f).mean()),flush=True)
 print('shapes',x.shape,z.shape,q.shape,'eps',enc.norms_block[-1].eps,'rope',enc.blocks[0].attn.pretrained_grid_size,flush=True)
if __name__=='__main__':run()
