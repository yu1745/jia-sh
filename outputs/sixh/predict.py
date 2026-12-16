from common import *
@torch.no_grad()
def four_views(model,x,codec,mode='single'):
 # All views are transformed back to a common 30 Hz timeline before averaging.
 modes={'single':[(0,0)],'mirror':[(0,0),(1,0)],'reverse':[(0,0),(0,1)],'four':[(0,0),(1,0),(0,1),(1,1)]}
 per_view=[]
 for flip,rev in modes[mode]:
  xx=x
  if flip:xx=xx.flip(3)
  if rev:xx=xx.reshape(len(x),25,192,112,4,3).flip((1,4)).reshape_as(x)
  a,v,h=model(xx)
  if flip or rev:
   pose,tr=unpack(a,v,codec)
   if flip:
    pose=flipj(pose);tr=tr*tr.new_tensor([-1.,1.,1.])
    h=h[:,swap].reshape(-1,17,24,14).flip(3).flatten(2)
   if rev:
    pose=pose.flip(1);tr=tr.flip(1)-tr[:,-1:]
    h=h.reshape(len(x),25,17,-1).flip(1).flatten(0,1)
   a=codec.encode(pose.reshape(len(x),25,204))
   v=(torch.diff(tr,dim=1,prepend=tr[:,:1])*30).reshape(len(x),25,12)
  per_view.append((a,v,h))
 return tuple(torch.stack(v).mean(0) for v in zip(*per_view))
class Ensemble(nn.Module):
 def __init__(self,model,teacher,mode):
  super().__init__()
  self.model=model;self.teacher=teacher;self.mode=mode
 def forward(self,x):return four_views(self.model,x,self.teacher,self.mode)
@torch.no_grad()
def predict_rgb(model,teacher,frames,mode='single'):
 """Input uint8 [B,100,H,W,3] RGB, portrait 9:16. Positions in metres relative to frame zero."""
 assert frames.ndim==5 and frames.shape[1]==100 and frames.shape[-1]==3 and frames.dtype==torch.uint8
 if abs(frames.shape[3]/frames.shape[2]-9/16)>.015:raise ValueError('Expected portrait 9:16')
 model.eval()
 x=frames.cuda().flatten(0,1).permute(0,3,1,2).float()
 x=F.pad(F.interpolate(x,(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
 x=x.permute(0,2,3,1).reshape(len(frames),25,4,192,112,3).permute(0,1,3,4,2,5).reshape(len(frames),25,192,112,12)
 a,v,_=four_views(model,x.round()/127.5-1,teacher,mode)
 pose,tr=unpack(a,v,teacher)
 return dict(tokens=a,velocity=v,joints_local=pose,center_displacement=tr)
if __name__=='__main__':
 torch.set_num_threads(3)
 teacher=teacher_init();dev=dataset('dev',3)
 for name in sys.argv[1:]:
  m=restore(H.parent/'scale10k/m26.pt' if name=='m26' else H/(name+'.pt'))
  results={}
  for mode in ('single','mirror','reverse','four'):
   met,s,ids=evaluate(Ensemble(m,teacher,mode),dev,teacher)
   print(name,mode,len(ids),*[round(met[k],4) for k in ['loss','joint_mm','depth_mm','xyz_mm']],flush=True)
   results[mode]=met
  atomic(H/('views_'+name+'.json'),results)

