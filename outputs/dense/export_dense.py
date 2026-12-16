from evaluate_dense import *
@torch.inference_mode()
def dense(m,x):
 # Input is one uninterrupted 30 Hz sequence. Every 4 observations map to one vector.
 t=len(x)//4
 a=torch.from_numpy(x[:4*t]).cuda()
 if t<=60:return m(a[None])[0].cpu().numpy()
 starts=torch.tensor(np.unique(np.r_[np.arange(0,t-59,15),t-60]),device='cuda')
 windows=a[starts[:,None]*4+torch.arange(240,device='cuda')]
 z=torch.cat([m(v) for v in windows.split(128)])
 w=torch.sin((torch.arange(60,device='cuda')+.5)*math.pi/60).square()
 ix=(starts[:,None]+torch.arange(60,device='cuda')).flatten()
 out=torch.zeros(t,32,device='cuda').index_add_(0,ix,(z*w[None,:,None]).flatten(0,1))
 return F.normalize(out).cpu().numpy()
if __name__=='__main__':
 m=load(240)
 for part in ['test','dev','train']:
  vec=[];ids=[]
  for k,start,x in tracks(part):
   v=dense(m,x)
   assert len(v)*4==len(x)
   vec.append(v);ids.append(np.column_stack([np.full(len(v),k),start+np.arange(len(v))*4]))
  emb=np.concatenate(vec);index=np.concatenate(ids).astype('i')
  assert np.allclose(np.linalg.norm(emb,axis=1),1,atol=.0002)
  assert len(emb)==len(np.load(D/(part+'_ids.npy')))*30
  np.savez(H/(prefix+part+'_8s.npz'),vmd_frame=index,embedding=emb.astype('f2'))
  print(part,emb.shape,len(np.unique(index[:,0])),flush=True)
