from temporal_fit import MultiFrame,dest,encoder,np,torch
from temporal_data import prep
import subprocess
@torch.inference_mode()
def run():
 e=encoder()
 models={}
 for k in ['original','base','loss','delta','match']:
  m=MultiFrame(e,k)
  if k!='original':m.load_state_dict(torch.load(dest/f'{k}.pt',map_location='cpu',weights_only=True))
  models[k]=m.cuda().eval()
 slot=[]
 for key,start in [('korean',4),('korean',10),('korean',22),('real',38),('full2',18),('red',27)]:
  vf='fps=30,scale=224:384:force_original_aspect_ratio=decrease,pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080'
  frames=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-ss',str(start),'-i',str(dest.parent/'v2'/f'{key}.mp4'),'-vf',vf,'-frames:v','130','-an','-pix_fmt','rgb24','-f','rawvideo','-']),'u1').reshape(-1,384,224,3)
  a=np.stack([frames[i:i+20] for i in range(0,120,10)])
  hook=e.blocks[-1].register_forward_pre_hook(lambda module,args:slot.append(args[0].detach()))
  with torch.autocast('cuda',dtype=torch.bfloat16):
   e(prep(a));hook.remove()
   x=slot.pop()
   p=np.stack([m(x)[0].cpu().numpy() for m in models.values()],1)
  t=start+(np.arange(12)*10+9.5)/30
  np.savetxt(dest/f'{key}_{start}.csv',np.column_stack([t,p.reshape(12,-1)]),delimiter=',',header='seconds,'+','.join(f'{k}_{name}' for k in models for name in ['hip','squat','arm','bend']),comments='')
  print(key,start,'hip',p[:,:,0].mean(0).round(3),'squat',p[:,:,1].mean(0).round(3),flush=True)
if __name__=='__main__':run()
