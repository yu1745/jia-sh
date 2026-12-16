from common import *
@torch.no_grad()
def challenge(records,mode):
 out=[]
 for x,j,c,u,ids in records:
  imgs=[]
  for chunk in x.split(4):
   a=chunk.cuda().float().permute(0,1,4,2,3).reshape(-1,3,192,112)/255.
   if mode=='soft':
    a=F.interpolate(F.interpolate(a,size=(116,68),mode='area'),size=(192,112),mode='bilinear',align_corners=False)
    a=(a*48).round()/48
   elif mode=='light':
    a=a.pow(1.38)*a.new_tensor([.76,.85,.96])[None,:,None,None]+.03
   elif mode=='framing':
    a=F.pad(F.interpolate(a,size=(168,98),mode='bilinear',align_corners=False),(10,4,8,16),mode='replicate')
   else:raise ValueError(mode)
   imgs.append((a.clamp(0,1)*255).round().byte().reshape(-1,25,12,192,112).permute(0,1,3,4,2).contiguous().cpu())
  if mode=='framing':u=u*.875+torch.tensor([10/112,8/192])
  out.append((torch.cat(imgs),j,c,u,ids))
 return out
if __name__=='__main__':
 torch.set_num_threads(3)
 teacher=teacher_init();dev=dataset('dev',3)
 for name in sys.argv[1:]:
  m=restore(H.parent/'scale10k/m26.pt' if name=='m26' else H/(name+'.pt'))
  results={}
  for mode in ('clean','light','soft','framing'):
   met,s,ids=evaluate(m,dev if mode=='clean' else challenge(dev,mode),teacher)
   print(name,mode,len(ids),*[round(met[k],4) for k in ['loss','joint_mm','depth_mm','xyz_mm']],flush=True)
   results[mode]=met
  atomic(H/('stress_'+name+'.json'),results)
  del m
