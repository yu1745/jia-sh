"""Paired lower-frame ablation at fixed scale and with portrait zoom."""
from train import QueryNet,torch
from generate import motion,root,names
from expand import plan,out,half
from restart_rgb import Renderer,recipes,backbone,load_file
import cv2,numpy as np,json

@torch.inference_mode()
def main():
 jobs=plan()[-half:]
 e=backbone()
 e.blocks[8:].float();e.norms_block[-1].float()
 e.load_state_dict(load_file(str(root/'work/jepa/model.safetensors')),strict=True)
 e.eval()
 heads=[]
 for seed in [11,23,37]:
  m=QueryNet(True)
  m.load_state_dict(torch.load(out/'long'/f'D{seed}.pt',map_location='cpu',weights_only=True))
  heads.append(m.eval().cuda())
 def predict(rgb):
  x=torch.as_tensor(rgb,device='cuda').float().reshape(12,20,384,224,3)/255
  x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,4,1,2,3).contiguous().bfloat16()
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=e(x).reshape(12,10,336,768).half()
   return torch.stack([m(z) for m in heads]).mean(0).cpu().numpy()
 ren=Renderer(indoor=False)
 result=[];pics=[]
 for i in range(0,half,12):
  c=jobs[i]
  recipe=dict(recipes[1238],aim=.88,fov=41.,tint=16777215,wear=c['body'],theta=c['theta'],**c['style'])
  rgb=ren.render(recipe,data=np.concatenate([motion(j) for j in jobs[i:i+12]]))
  variants=[rgb]
  for bottom in (268,232):
   masked=rgb.copy()
   masked[:,bottom:]=128
   variants.append(masked)
  for bottom,w in [(268,140),(232,119)]:
   crop=rgb[:,bottom-round(w*384/224):bottom,112-w//2:112-w//2+w]
   variants.append(np.stack([cv2.resize(f,(224,384)) for f in crop]))
  if i in (0,12,120,204):
   pics.append(cv2.resize(np.hstack([v[20] for v in variants])[:,:,::-1],(700,240)))
   cv2.imwrite(str(out/'legs.jpg'),np.vstack(pics))
  result.append(np.stack([predict(v) for v in variants]))
  if i%48==0:print(i,flush=True)
 ren.close()
 preds=np.concatenate(result,axis=1)
 y=np.array([j['y'] for j in jobs])
 np.savez(out/'legs.npz',p=preds,y=y)
 ref=np.mean([np.load(out/'long'/f'pred{s}.npz')['D'][-half:] for s in [11,23,37]],axis=0)
 print('baseline deviation',abs(ref-preds[0]).mean())
 scores={}
 for key,p in zip(['full','mask268','mask232','zoom268','zoom232'],preds):
  scores[key]={}
  for j,name in enumerate(names):
   a=p[y[:,j]==0,j];b=p[y[:,j]>0,j]
   scores[key][name]=[float(v) for v in (a.mean(),(a>=.25).mean(),b.mean(),(b>=.25).mean(),abs(p[:,j]-y[:,j]).mean())]
   print(key,name,np.round(scores[key][name],3))
 (out/'legs.json').write_text(json.dumps(scores,indent=2))
if __name__=='__main__':main()
