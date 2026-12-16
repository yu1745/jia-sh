"""Use the dual checkpoint on RGB frames in the same portrait framing as the training videos."""
from dual import restore, torch, np, F
from predict_real import infer
@torch.inference_mode()
def encode_dual(model,packed):
 # Only the first 32 channels are unit-normalized, internally in DualEncoder.
 return model(packed.float()/127.5-1)
@torch.inference_mode()
def predict_rgb(encoder,decoder,frames):
 if frames.ndim!=4 or frames.dtype!=np.uint8 or frames.shape[1:] not in [(192,108,3),(192,112,3)]:
  raise ValueError('Expected uint8 RGB: T x 192 x (108 or 112) x 3 at 30 fps')
 if len(frames)<240:raise ValueError('Provide at least 8 seconds')
 if frames.shape[2]==108:frames=np.pad(frames,((0,0),(0,0),(2,2),(0,0)),constant_values=128)
 return infer(encoder,decoder,frames,encode_dual)
if __name__=='__main__':
 from dual import Q
 v,m=restore()
 frames=np.load(Q/'0.npy')
 a=predict_rgb(v,m,frames)
 assert a.shape==(240,11) and np.isfinite(a).all() and np.abs(a[:,2:5]).max()<1.001
 print('inference OK',a.shape)
