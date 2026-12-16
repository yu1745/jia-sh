from train_video import *
from decoder import Decoder
from predict_real import project
def restore():
 core=backbone()
 ck=torch.load(J/'joint.pt',map_location='cpu',weights_only=True)
 v=Adapter().cuda().to(memory_format=torch.channels_last)
 v.load_state_dict(ck['adapter'])
 m=Decoder(288,6).cuda();m.load_state_dict(ck['decoder'])
 return core,v.eval(),m.eval()
@torch.no_grad()
def window(models,rgb):
 core,v,m=models
 assert rgb.shape==(240,192,112,3) and rgb.dtype==np.uint8
 mean=torch.tensor([.485,.456,.406],device='cuda');std=torch.tensor([.229,.224,.225],device='cuda')
 x=torch.from_numpy(np.ascontiguousarray(rgb)).cuda().view(4,60,192,112,3)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=core(((x.float()/255-mean)/std).permute(0,4,1,2,3).bfloat16())
 features=z.view(1,60,2,84,768).float().mean(2).half()
 tokens=v(features)
 p,r=m(tokens.half().float())
 from decoder import ortho
 return p[0].cpu().numpy(),ortho(r)[0].cpu().numpy(),tokens[0].cpu().numpy()
@torch.no_grad()
def predict_rgb(models,rgb,stride=12):
 if len(rgb)<240 or not 1<=stride<240:raise ValueError('Need >=240 frames and stride between 1 and 239')
 if rgb.shape[1:]==(192,108,3):rgb=np.pad(rgb,((0,0),(0,0),(2,2),(0,0)),constant_values=127)
 n=len(rgb);starts=np.unique(np.r_[np.arange(0,n-239,stride),n-240])
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 rot=np.zeros((n,3,3));v=np.zeros((n,3));tot=np.zeros(n);cnt=np.zeros(n)
 for k in starts:
  p,r,_=window(models,rgb[k:k+240])
  rot[k:k+240]+=r*w[:,None,None];tot[k:k+240]+=w
  v[k+1:k+240]+=np.diff(p,axis=0)*w[1:,None];cnt[k+1:k+240]+=w[1:]
 v[1:]/=cnt[1:,None]
 return project(v.cumsum(0),rot/tot[:,None,None])
if __name__=='__main__':
 models=restore()
 a=frames(plan()['full'][0]).reshape(240,192,112,3)
 x=predict_rgb(models,a)
 assert x.shape==(240,11) and np.isfinite(x).all()
 p,r,z=window(models,a)
 ref=np.load(J/'predictions.npz')['full'][:60]
 cos=(ref*z).sum(-1).mean()
 print('inference',x.shape,'vs cached cosine',cos)
 assert cos>.999
