from pathlib import Path
import sys,subprocess
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'semantic_v4'))
from predict import Model,torch,np,forward,combine,convert,names
sys.path.insert(0,str(folder.parents[1]/'checkpoint'))
import reproduce
src=Path.home()/'Downloads/视觉.mp4'
@torch.inference_mode()
def run():
 net=Model()
 net.load_state_dict(torch.load(folder.parent/'semantic_v4/best.pt',map_location='cpu',weights_only=True))
 net=net.cuda().eval()
 enc=reproduce.core()
 n=888
 rgb=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(src),'-vf','scale=224:346:flags=area,pad=224:384:0:19:color=0x808080','-frames:v',str(n),'-pix_fmt','rgb24','-an','-f','rawvideo','-']),'u1').reshape(n,384,224,3).copy()
 starts=np.arange(0,n-239,72)
 z=torch.cat([reproduce.features_rgb(enc,rgb[i:i+240]).cpu() for i in starts])
 torch.save(z,folder.parents[1]/'cache/v4_waist/real.pt')
run()
