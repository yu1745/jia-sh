from pathlib import Path
import sys,subprocess
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'outputs/semantic_v4'))
from predict import Model,torch,np,forward,combine,convert
sys.path.insert(0,str(root/'checkpoint'))
import reproduce

@torch.inference_mode()
def run():
 net=Model()
 net.load_state_dict(torch.load(root/'outputs/semantic_v4/best.pt',map_location='cpu',weights_only=True))
 net.cuda().eval()
 enc=reproduce.core()
 n=480
 starts=np.arange(0,n-239,80)
 out=root/'artifacts/action_query'
 results={}
 for key,pre in [('full',''),('mask','drawbox=y=520:x=0:w=iw:h=ih-520:color=0x808080:t=fill,'),('near','crop=292:520:94:0,')]:
  filters=pre+'fps=30,scale=224:384:force_original_aspect_ratio=decrease:flags=area,pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080'
  rgb=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(out/'v2/full1.mp4'),'-vf',filters,'-frames:v',str(n),'-an','-pix_fmt','rgb24','-f','rawvideo','-']),'u1').reshape(n,384,224,3).copy()
  z=torch.cat([reproduce.features_rgb(enc,rgb[i:i+240]).cpu() for i in starts])
  _,axes=convert(torch.tensor(combine(forward(net,z).numpy(),n,starts),dtype=torch.float32))
  results[key]=np.asarray(axes)[:,[5,4,3]]
  delta=abs(results[key]-results['full'])
  delta[:,0]=np.minimum(delta[:,0],360-delta[:,0])
  print(key,delta.mean(0),np.percentile(delta,90,axis=0),flush=True)
 np.savez(out/'roll_view/v4_real_framing.npz',**results)
if __name__=='__main__':run()
