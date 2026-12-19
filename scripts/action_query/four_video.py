from action_cache_paths import action_cache
from train import torch,QueryNet
from generate import root,out,np
import subprocess
folder=out.parent/'v3'
folder.mkdir(exist_ok=True)
cache=action_cache('real4')
cache.mkdir(exist_ok=True)
videos={'portrait':'red','red':'red','full1':'full1','korean':'korean','real':'real','full2':'full2','black':'black'}
@torch.inference_mode()
def encode():
 from restart_rgb import backbone,load_file
 e=backbone()
 e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(root/'work/jepa/model.safetensors')),strict=True)
 e.eval()
 for name,key in videos.items():
  dest=cache/name
  dest.mkdir(exist_ok=True)
  if (dest/'done').exists():continue
  path={'red':root/'outputs/BV1axJ969EpA.mp4','black':root/'outputs/BV1rRhGekE4N.mp4','korean':root.home()/'Downloads/TwitterSaver.Net_C8zvVW_3APqe4yVT_1080p.mp4'}.get(key,out.parent/'v2'/f'{key}.mp4')
  vf='fps=30,'+('crop=1260:2160,' if name=='portrait' else '')+'scale=224:384:force_original_aspect_ratio=decrease,pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080'
  cmd=['ffmpeg','-nostdin','-v','error','-i',str(path),'-vf',vf,'-pix_fmt','rgb24','-an','-f','rawvideo','-']
  prev=b'';n=224*384*3;i=0
  with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
   while True:
    data=prev+stream.stdout.read(130*n-len(prev))
    if len(data)<20*n:break
    x=torch.tensor(np.frombuffer(data,'u1').reshape(-1,384,224,3),device='cuda').float()/255
    x=x.unfold(0,20,10).movedim(-1,1)
    x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
    with torch.autocast('cuda',dtype=torch.bfloat16):z=e(x).reshape(len(x),10,336,768).half()
    np.save(dest/f'{i}.npy',z.cpu().numpy())
    i+=1;prev=data[len(x)*10*n:]
   assert stream.wait()==0 and i>0
  (dest/'done').write_text(str(i))
  print(name,i,flush=True)
if __name__=='__main__':encode()
