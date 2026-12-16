"""Run a 100-frame 30 Hz RGB window using the selected local model."""
import argparse
from predict import H,restore,teacher_init,predict_rgb,np,torch
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('input',help='uint8 [100,H,W,3] RGB .npy, portrait 9:16')
 parser.add_argument('output',help='new .npz file')
 parser.add_argument('--mirror',action='store_true')
 args=parser.parse_args()
 frames=np.load(args.input,allow_pickle=False)
 if frames.ndim!=4:raise ValueError('Expected [100,H,W,3]')
 model=restore(H/'best.pt')
 result=predict_rgb(model,teacher_init(),torch.from_numpy(frames[None]),'mirror' if args.mirror else 'single')
 with open(args.output,'xb') as f:np.savez_compressed(f,**{k:v[0].cpu().numpy() for k,v in result.items()})
 print({k:list(v.shape[1:]) for k,v in result.items()})
