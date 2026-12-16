"""Opt-in RGB smoke test for the selected orientation head. No position or auto-recentering."""
from orient_eval import O,load,seeds,angles,ortho,error,feature_rows,json,torch,np,time
def winner():
 info=json.loads((O/'selection.json').read_text())
 k=info['best']
 s=seeds[int(np.argmin(info['scores'][k]['individual']))]
 return k,s
@torch.inference_mode()
def prepare_models():
 from test_high import restore
 core,_,_=restore()
 k,s=winner()
 return core,load(k,s)
@torch.inference_mode()
def features_rgb(core,frames):
 from cache_stride import prepare,order
 x=np.asarray(frames)
 if x.shape==(240,384,216,3):x=np.pad(x,((0,0),(0,0),(4,4),(0,0)),constant_values=127)
 if x.shape!=(240,384,224,3) or x.dtype!=np.uint8:raise ValueError('Expected 240 RGB uint8 frames at 224 by 384 or 216 by 384.')
 idx=order(6).cuda();rev=idx.argsort()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  z=(core.patch_embed(prepare(x))+core.video_mod_embed).reshape(120,336,768)
  z=z.index_select(0,idx).reshape(12,3360,768)
  for blk in core.blocks:z=blk(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
  z=core.norms_block[-1](z).reshape(120,336,768).index_select(0,rev)
  return z.reshape(60,2,12,2,7,2,768).mean((1,3,5)).half().reshape(1,60,84,768)
@torch.inference_mode()
def infer_clip(models,frames):
 core,m=models
 return ortho(m(features_rgb(core,frames)))[0].cpu().numpy()
@torch.inference_mode()
def check():
 from probe_train import P
 k,s=winner()
 models=prepare_models();out=[]
 for i in [81,76,206,95]:
  x=np.load(P/f'fail_{i}.npy')
  a=feature_rows([i]).cuda()
  z=features_rgb(models[0],x)
  cosine=torch.nn.functional.cosine_similarity(z.float(),a.float(),dim=-1).mean().item()
  assert cosine>.995
  p=ortho(models[1](z))
  ref=ortho(models[1](a))
  e=error(p,ref)
  assert torch.isfinite(p).all() and (torch.det(p)-1).abs().max()<1e-3
  out.append(dict(cache=i,cos=cosine,mean_deg=e.mean().item(),p95_deg=e.quantile(.95).item()))
 torch.cuda.synchronize();t=time.perf_counter()
 for _ in range(5):mat=infer_clip(models,x)
 dur=(time.perf_counter()-t)/5
 assert mat.shape==(240,3,3)
 np.savetxt(O/'sample_10196.csv',np.c_[np.arange(240)/30,angles(mat)],delimiter=',',header='seconds,roll_deg,pitch_deg,yaw_deg',comments='')
 stats=dict(kind=k,seed=s,checks=out,seconds_per_clip=dur)
 (O/'rgb_check.json').write_text(json.dumps(stats,indent=2))
 print(stats)
if __name__=='__main__':check()
