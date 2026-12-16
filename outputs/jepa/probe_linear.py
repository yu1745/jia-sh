from probe_train import *
import csv
# Fixed linear regression with development-selected shrinkage, one score per 4-frame token.
def ridge(x,g,mask,angle):
 x=x.reshape(-1,x.shape[-1]);g=g.reshape(len(x),-1)
 n,m=N*60,D*60
 valid=mask.flatten()
 a=x[:n][valid[:n]]
 mean=a.mean(0);sd=a.std(0).clamp_min(.0001)
 x=(x-mean)/sd
 a=x[:n][valid[:n]];b=g[:n][valid[:n]]
 intercept=b.mean(0)
 c=(a.T@a).double()/len(a);d=(a.T@(b-intercept)).double()/len(a)
 dev=valid[n:m]
 best=1e9
 for alpha in [1e-5,1e-4,.001,.01,.1,1.,10.]:
  w=torch.linalg.solve(c+alpha*torch.eye(len(c)),d).float()
  v=x[n:m]@w+intercept
  e=1-F.cosine_similarity(v,g[n:m]) if angle else (v-g[n:m]).abs().flatten()
  err=e[dev].mean().item()
  if err<best:best=err;sel=alpha;out=x[m:]@w+intercept
 return out,g[m:],valid[m:],sel
def run():
 a=torch.from_numpy(np.load(T/'targets.npy')).view(2001,60,4,12).mean(2)
 yaw=a[:,:,[5,11]];ok=yaw.norm(dim=-1)>.25;yaw=F.normalize(yaw,dim=-1)
 dep=a[:,:,2:3]
 delta=torch.zeros_like(dep);delta[:,2:-2]=dep[:,4:]-dep[:,:-4]
 mask=torch.ones_like(ok);mask[:,:2]=False;mask[:,-2:]=False
 rows=[]
 for n in ('resnet','k6_space'):
  h=data(n,'ln').float()
  center=h[:N].mean((0,1));flat=h[:N].flatten(0,1)-center
  pc=torch.linalg.eigh(flat.T@flat)[1][:,-32:]
  for part in ['pre','hidden','ln','linear','token','null','pca32','rand1','rand2','rand3']:
   if part=='pca32':x=(h-center)@pc
   elif part.startswith('rand'):
    g=torch.Generator().manual_seed(int(part[-1]))
    x=h@torch.linalg.qr(torch.randn(256,32,generator=g))[0]
   elif part=='ln':x=h
   else:x=data(n,part).float()
   v,y,o,ra=ridge(x,yaw,ok,True)
   err=F.cosine_similarity(v,y).clamp(-1,1).acos().rad2deg()[o]
   q,p,active,rd=ridge(x,delta,mask,False)
   mv=active&(p[:,0].abs()>=.08);st=active&(p[:,0].abs()<=.02)
   row=dict(model=n,layer=part,yaw=err.mean().item(),severe=(err>90).float().mean().item()*100,
    delta_mm=1000*(q-p).abs()[active].mean().item(),sign=100*(q[mv]*p[mv]>0).float().mean().item(),hit=100*(q[mv]*p[mv].sign()>=.08).float().mean().item(),fp=100*(q[st].abs()>=.08).float().mean().item(),yaw_reg=ra,depth_reg=rd)
   rows.append(row);print(n,part,*[round(row[k],2) for k in ('yaw','delta_mm','sign','hit','fp')],flush=True)
 with (L/'linear.csv').open('w',newline='',encoding='utf-8-sig') as file:
  w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
