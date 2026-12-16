from eval_stride import *
from decoder import ortho
@torch.inference_mode()
def models(name=None):
 if name is None:name=json.loads((A/'selection.json').read_text())['best']
 m,k,step=restore_head(name)
 core,v,_=restore()
 return core,v,m,k
@torch.inference_mode()
def one(models,x):
 core,v,m,k=models
 assert x.shape==(240,384,224,3) and x.dtype==np.uint8
 f=features(core,v,prepare(x),k)
 z,p,r=m(f[None])
 return p[0].cpu().numpy(),ortho(r)[0].cpu().numpy(),z[0].cpu().numpy()
@torch.inference_mode()
def infer_rgb(models,x,stride=12):
 if x.shape[1:]==(384,216,3):x=np.pad(x,((0,0),(0,0),(4,4),(0,0)),constant_values=127)
 n=len(x);assert n>=240 and 0<stride<240
 starts=np.unique(np.r_[np.arange(0,n-239,stride),n-240])
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 rot=np.zeros((n,3,3));v=np.zeros((n,3));tot=np.zeros(n);cnt=np.zeros(n)
 for k in starts:
  p,r,_=one(models,x[k:k+240])
  rot[k:k+240]+=r*w[:,None,None];tot[k:k+240]+=w
  v[k+1:k+240]+=np.diff(p,axis=0)*w[1:,None];cnt[k+1:k+240]+=w[1:]
 v[1:]/=cnt[1:,None]
 return project(v.cumsum(0),rot/tot[:,None,None])
if __name__=='__main__':
 pack=models()
 def test(i,x):
  result=infer_rgb(pack,x)
  assert result.shape==(240,11) and np.isfinite(result).all()
  with torch.inference_mode():
   cached=arrays([42+i],pack[-1],True).cuda()
   z=pack[2](cached)[0][0].cpu().numpy()
   prior=one(pack,x)[2]
   cos=float((prior*z).sum(1).mean());print('cached cosine',cos,flush=True)
   assert cos>.999
 print(render(plan()['full'][:1],test))
