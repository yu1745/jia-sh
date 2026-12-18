from grid_report import *
def run():
 a=prep(336,159)
 keep=torch.zeros(24,14,dtype=torch.bool,device='cuda')
 keep[8:16,4:12]=True;keep=keep.flatten()
 pred=[];att=[]
 for s in [11,23,37]:
  m=Grid(336).cuda()
  m.load_state_dict(torch.load(dest/f'336_{s}.pt',map_location='cpu',weights_only=True));m.eval()
  bias=m.bias.clone()
  pp=[];aa=[]
  for x in a.split(6):
   z=x.cuda()
   with torch.autocast('cuda',dtype=torch.float16):
    weights=(m.key(z).float()+bias*m.scale).softmax(-2)
    aa.append(weights[:,:,~keep].sum(2).mean(-1).cpu().numpy())
   m.bias.copy_(bias)
   v=m(z)
   b=z.reshape(len(z),60,12,2,7,2,768)
   pooled=b.mean((3,5),keepdim=True).expand_as(b).reshape_as(z)
   vp=m(pooled)
   # Mask keys after applying learned bias. Softmax renormalizes over the crop.
   def only(mask):
    class Masked(nn.Module):
     def forward(self,x): return key(x).masked_fill(mask[:,None],float('-inf'))
    key=m.key;m.key=Masked()
    q=m(z);m.key=key;return q
   vc=only(~keep);vo=only(keep)
   pp.append(torch.stack([v,vc,vo,vp],1).cpu().numpy())
  pred.append(np.concatenate(pp));att.append(np.concatenate(aa))
  print(s,abs(pred[-1][:,0]-np.load(dest/f'336_{s}.npy')).max(),flush=True)
 a=np.mean(att,0).repeat(4,axis=1)
 print('outside attention',a.mean(),a[g].mean(),a[h>=.65].mean())
 vv=np.mean(pred,0)
 np.savez(dest/'mask.npz',v=vv,att=a)
 for i,label in enumerate(['full','crop','outside','blockmean']):
  v=vv[:,i]
  print(label,metrics(v,h),np.percentile(boot(v)-boot(vv[:,0]),[2.5,97.5],axis=0))
if __name__=='__main__':
 with torch.inference_mode():run()
