"""Score each 20-frame window, 10-frame hop, without skeleton input."""
from train import QueryNet,torch
from generate import root,out,names,np,json,sys,Path
import argparse,subprocess,csv

@torch.inference_mode()
def run(args):
 from restart_rgb import backbone,load_file
 e=backbone()
 e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(root/'work/jepa/model.safetensors')),strict=True)
 e.eval()
 folder=out.parent/'v2' if args.large or args.long else out
 k=args.model or json.loads((folder/'results.json').read_text())['choice']
 if args.long:
  if args.model not in ('A','D'):raise ValueError('Specify --model A or --model D with --long')
  folder=folder/'long'
 heads=[]
 for seed in [11,23,37]:
  m=QueryNet(k in 'BD')
  m.load_state_dict(torch.load(folder/f'{k}{seed}.pt',map_location='cpu',weights_only=True))
  heads.append(m.eval().cuda())
 for video,csv_path in [(args.video,args.csv)]+[(Path(v),Path(p)) for v,p in args.extra]:
  score(video,csv_path,e,heads,k,args.batch)

def score(video,csv_path,e,heads,k,batch):
 cmd=['ffmpeg','-nostdin','-v','error','-i',str(video),'-vf','fps=30,scale=224:384:force_original_aspect_ratio=decrease,pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080','-pix_fmt','rgb24','-an','-f','rawvideo','-']
 n=224*384*3;prev=b'';rows=[]
 with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
  while True:
   data=prev+stream.stdout.read((batch+1)*10*n-len(prev))
   if len(data)<20*n:break
   x=torch.tensor(np.frombuffer(data,'u1').reshape(-1,384,224,3),device='cuda').float()/255
   x=x.unfold(0,20,10).movedim(-1,1)
   x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
   with torch.autocast('cuda',dtype=torch.bfloat16):
    z=e(x).reshape(len(x),10,336,768).half()
    ps=torch.stack([m(z) for m in heads]).mean(0).cpu().tolist()
   for p in ps:rows.append([(len(rows)*10+9.5)/30,*p])
   prev=data[len(ps)*10*n:]
  if stream.wait()!=0 or not rows:raise ValueError('Need at least 20 frames of valid 30 fps video')
 with csv_path.open('x',newline='') as f:
  w=csv.writer(f);w.writerow(['center_sec',*names]);w.writerows(rows)
 print(csv_path,k,len(rows),rows[0],flush=True)
if __name__=='__main__':
 cli=argparse.ArgumentParser()
 cli.add_argument('video',type=Path);cli.add_argument('csv',type=Path)
 cli.add_argument('--model',choices=list('ABCD'))
 cli.add_argument('--large',action='store_true')
 cli.add_argument('--long',action='store_true')
 cli.add_argument('--batch',type=int,choices=range(1,17),default=1)
 cli.add_argument('--extra',nargs=2,action='append',default=[])
 run(cli.parse_args())
