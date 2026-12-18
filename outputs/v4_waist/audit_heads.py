from grid_report import *
@torch.inference_mode()
def run():
 x=prep(336,159)
 for seed in [11,23,37]:
  m=Grid(336).cuda()
  m.load_state_dict(torch.load(out/f'space_original/336_{seed}.pt',map_location='cpu',weights_only=True));m.eval()
  coords=torch.stack(torch.meshgrid(torch.arange(24.),torch.arange(14.),indexing='ij'),-1).cuda().reshape(336,2)
  pts=torch.tensor(np.load(out/'space/uv.npy')[:159,:,:2].mean(2).reshape(159,60,4,2).mean(2)[:,:,::-1].copy(),device='cuda').float()/16-.5
  def collect(z,j):
   with torch.autocast('cuda',dtype=torch.float16):log=m.key(z)
   w=(log.float()+m.bias*m.scale).softmax(-2).transpose(-1,-2)
   close=((coords[None,None]-j[:,:,None])**2).sum(-1)<4.
   local=((coords[:,0]>=8)&(coords[:,0]<16)&(coords[:,1]>=4)&(coords[:,1]<12))
   flat=w.flatten(0,1)
   overlaps=torch.minimum(flat[:,:,None],flat[:,None])[:,:, :, :].sum(-1)
   mask=torch.triu(torch.ones(4,4,dtype=torch.bool,device='cuda'),diagonal=1)
   return torch.stack([(1/w.square().sum(-1)).mean(-1),w[:,:,:,local].sum(-1).mean(-1),(w*close[:,:,None]).sum(-1).mean(-1),overlaps[:,mask].mean(-1).reshape(len(j),60)],-1).cpu().numpy()
  z=np.concatenate([collect(v.cuda(),j) for v,j in zip(x.split(8),pts.split(8))])
  print('effective size,local,near hip,overlap',seed,z.mean((0,1)),z[g.reshape(len(g),60,4).any(-1)].mean(0))
 v=np.mean([np.load(out/'space_original'/f'336_{s}.npy') for s in [11,23,37]],axis=0)
 for t in [.1,.15,.2,.25,.3,.35]:
  b=v>=t;print('threshold',t,g[b].mean(),b[g].mean(),b[~g].mean())
 for s in [0,53,106]:
  print('appearance',s,metrics(v[s:s+53],h[s:s+53]))
 print('relative r by avatar',np.corrcoef(v.reshape(3,-1)))
if __name__=='__main__':run()
