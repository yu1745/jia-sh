"""Offline video inference with original ViT-B/16 and the selected amplitude + signed heads."""
from pathlib import Path
import numpy as np,torch,sys,json,subprocess,argparse
from restart_heads import model,variants
from safetensors.torch import load_file
H=Path(__file__).resolve().parent
D=H/'restart'
sys.path.insert(0,str(H.parent/'jepa'))
from features import backbone
def load(paired=None):
 e=backbone()
 e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(H.parents[1]/'work/jepa/model.safetensors')),strict=True)
 pick=json.loads((D/'summary.json').read_text())['dev_selection']
 assert len(pick)==5
 choice=max(pick,key=pick.get)
 if paired:
  folder=D/'paired'
  if paired in ('control','contrast','means','both'):folder=folder/'factorial'
  if paired in variants:folder=folder/'offsets'
  if paired in ('pre','pre_var','late','late_var'):folder=folder/'features'
  report=json.loads((folder/'report.json').read_text())
  choice=report['choice'] if paired=='auto' else paired
  assert choice in report['scores']
 signed=json.loads((D/'direction.json').read_text())['choice']
 heads={}
 for key in dict.fromkeys([choice,signed]):
  heads[key]=[]
  for seed in [11,23,37]:
   new=paired and key==choice
   m=model(key if key in variants else 'open' if new else ('plain' if key=='B_phase' else key[2:]))
   path=folder/f'{key}_{seed}.pt' if new else D/key/f'{seed}.pt'
   m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
   heads[key].append(m.eval().cuda())
 return e.eval(),choice,signed,heads
@torch.inference_mode()
def chunk(rgb,run):
 e,choice,signed,heads=run
 x=torch.as_tensor(rgb,device='cuda').float()/255
 x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2).reshape(12,20,3,384,224).transpose(1,2).contiguous().bfloat16()
 with torch.autocast('cuda',dtype=torch.bfloat16):a=e(x).reshape(1,60,2,336,768).mean(2).half()
 z={k:torch.stack([m(a)[0] for m in ms]).mean(0).cpu().numpy() for k,ms in heads.items()}
 amp=z[choice]
 phase=2*z[signed]-1 if signed=='B_phase' else z[signed][:,1]
 return np.column_stack([amp[:,0] if amp.ndim==2 else amp,phase])
def video(src,dst,paired=None):
 if dst.exists():raise FileExistsError(dst)
 run=load(paired)
 print('strength',run[1],'signed',run[2],flush=True)
 filt='fps=30,scale=224:384:force_original_aspect_ratio=decrease:flags=area,pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080'
 proc=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',str(src),'-vf',filt,'-pix_fmt','rgb24','-an','-f','rawvideo','-'],stdout=subprocess.PIPE)
 nbytes=384*224*3;stride=120
 weight=(.005+np.sin((np.arange(240)+.5)*np.pi/240)**2)[:,None]
 buf=np.empty((240,384,224,3),'u1')
 count=0;offset=0;parts=[]
 try:
  while True:
   data=proc.stdout.read(nbytes*(240-count))
   if len(data)%nbytes:raise RuntimeError('truncated RGB data')
   k=len(data)//nbytes
   if not k:break
   buf[count:count+k]=np.frombuffer(data,'u1').reshape(-1,384,224,3)
   count+=k
   if count<240:buf[count:]=buf[count-1]
   parts.append((offset,chunk(buf,run)[:count]))
   if count<240:break
   buf[:stride]=buf[stride:]
   offset+=stride;count=stride
  if proc.wait()!=0 or not parts:raise ValueError('No valid RGB frames')
 finally:
  if proc.poll() is None:proc.kill();proc.wait()
 n=parts[-1][0]+len(parts[-1][1]);total=np.zeros((n,2));mass=np.zeros((n,1))
 for first,z in parts:
  sl=slice(first,first+len(z));total[sl]+=weight[:len(z)]*z;mass[sl]+=weight[:len(z)]
 pred=total/mass
 assert np.isfinite(pred).all()
 np.savetxt(dst,np.c_[np.arange(n)/30,pred],delimiter=',',header='seconds,strength,signed_excursion',comments='',fmt='%.6f')
 print(n,dst)
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('video',type=Path);cli.add_argument('csv',type=Path)
 cli.add_argument('--paired',choices=['auto','unified','augment','match','strong','pre','pre_var','late','late_var',*variants,'control','contrast','means','both'])
 args=cli.parse_args();video(args.video,args.csv,args.paired)
