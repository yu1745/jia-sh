from vocab import *
def residual(x,z,model):
 idx=model['code'][0]['idx']
 u=model['code'][0]['U'][:,-3:]
 e=(x[:,:,idx]-z[:,:,idx]).reshape(-1,len(idx)*4)
 return torch.cat([(x[:,:,51:]-z[:,:,51:]).mean(1),e@u],-1)
def pack(x,model):
 a=x.view(-1,4,54)
 tokens=encode(x,model)
 r=residual(a,decode(tokens,model),model)
 k=[nearest(r[:,3*i:3*i+3],c) for i,c in enumerate(model['extra'])]
 return torch.cat([tokens,torch.stack(k,1)],1)
def unpack(t,model):
 z=decode(t[:,:6],model)
 z[:,:,51:]+=model['extra'][0][t[:,6].long()][:,None]
 idx=model['code'][0]['idx'];u=model['code'][0]['U'][:,-3:]
 z[:,:,idx]+=(model['extra'][1][t[:,7].long()]@u.T).reshape(len(t),4,-1)
 return z
def build():
 torch.manual_seed(48)
 model=torch.load(H/'parts.pt',map_location='cuda',weights_only=True)
 data=torch.from_numpy(np.load(P/'train.npy'))
 rs=[]
 for x in data.split(800):
  a=inputs(x.cuda())
  rs.append(residual(a.view(-1,4,54),decode(encode(a,model),model),model))
 r=torch.cat(rs)
 sub=r[torch.randperm(len(r),device='cuda')[:98304]]
 model['extra']=[fitvq(t.contiguous(),256) for t in sub.split(3,1)]
 torch.save(model,H/'refined.pt')
if __name__=='__main__':build()
