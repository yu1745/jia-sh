"""Two matched trials, fixed image encoder, no reference inputs at inference."""
import torch,numpy as np,csv,time
from torch import nn
from torch.nn import functional as F
import detector_tcn as dt
from detector_tcn import HERE,W,DEVICE
TRAIN=(1,3,4,5,6,7,8,9,10)
def target(k,f,theta):
    d=np.load(HERE.parent/f'labels/{k}.npz')
    x,y,z,w=d['rotation_xyzw'][f].T
    r=np.c_[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)].reshape(-1,3,3)
    c,s=np.cos(theta),np.sin(theta)
    view=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    xyz=d['position'][f]@view.T
    return xyz-xyz[0],view@r
def read(k,j,v):
    a=np.load(W/f'multi/{k}_{j}_{v}.npz')
    u,z=a['xy'],a['z']
    p,r=target(k,a['frames'],float(a['theta']))
    gt=(u[:,:34].reshape(-1,17,2)-.5)*[dt.FOV,-dt.FOV]
    depth=u[:,-1:]
    assert np.abs(p[:,2]-(depth[:,0]-depth[0,0])/.105).max()<.001
    return dt.ray(z[:,:,:2],u[:,34:37]),z[:,:,2],gt,r[:,:,:2].transpose(0,2,1).reshape(-1,6),depth,a['features']
def dataset():
    rows=[read(k,j,v) for k in TRAIN for j in range(8) for v in (0,1)]
    return [torch.tensor(np.stack(x),dtype=torch.float32,device=DEVICE) for x in zip(*rows)]
class Multi(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(101,128),nn.GELU(),nn.Linear(128,128))
        self.vision=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,48),nn.GELU())
        self.space=nn.Parameter(torch.randn(16,48)*.04)
        self.query=nn.Linear(128,48*3)
        self.mix=nn.Sequential(nn.Linear(48*3+128,128),nn.GELU(),nn.Linear(128,128))
        self.aux=nn.Linear(48*3,6)
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(128,128,3,padding=d,dilation=d,padding_mode='replicate'),nn.GELU(),nn.Dropout(.18),nn.Conv1d(128,128,1)) for d in (1,2,4))
        self.head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,43))
    def forward(self,x,s,v):
        f,h,l=dt.features(x,s)
        a=self.stem(f)
        aux=None
        if v is not None:
            visual=self.vision(v)+self.space
            q=self.query(a).unflatten(-1,(3,48))
            att=(q@visual.transpose(-1,-2)/48**.5).softmax(-1)
            pooled=(att@visual).flatten(2)
            aux=self.aux(pooled)
            a=a+self.mix(torch.cat([a,pooled],-1))
        a=a.transpose(1,2)
        for block in self.blocks:a=a+block(a)
        return self.head(a.transpose(1,2)),h,l,aux
def train(ds,use,steps=1250):
    torch.manual_seed(427)
    name='fusion' if use else 'pose'
    m=Multi().to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.02,fused=DEVICE=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    B=16
    log=[];start=time.time()
    for step in range(steps):
        ix=torch.randint(len(ds[0]),(B,),device=DEVICE)
        x,s,gt,r,d=[a[ix] for a in ds[:5]]
        v=ds[-1][ix] if use else None
        off=(torch.rand(B,1,1,2,device=DEVICE)-.5)*.032
        x=x+off+torch.randn_like(x)*.00032;gt=gt+off
        s=s+torch.randn_like(s)*.02
        y,h,l,aux=m(x,s,v)
        t=(gt-h.unsqueeze(2))/l.unsqueeze(2)
        center=t[:,:,11:13].mean(2)
        dr=y[:,:,:6]-r
        dc=y[:,:,6:8]-center*10
        e=(.48+y[:,:,8:9]*.1)/l-d
        de=e-e.mean(1,keepdim=True)
        loss=dr.abs().mean()*2+.36*dc.abs().mean()+.36*e.abs().mean()+.39*de.abs().mean()+.15*e.diff(dim=1).abs().mean()+.20*(y[:,:,9:]-t.flatten(2)).abs().mean()+.4*dr.diff(dim=1).abs().mean()
        if use:loss=loss+.25*(aux-r).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if step==0 or (step+1)%250==0:
            row=(name,step+1,loss.item(),dr.abs().mean().item(),de.abs().mean().item())
            log.append(row);print(row,round(time.time()-start),flush=True)
    torch.save(dict(model=m.state_dict(),clips=TRAIN,steps=steps,use_dino=use),HERE/f'multi_{name}.pt')
    return log
def load(name='fusion'):
    ck=torch.load(HERE/f'multi_{name}.pt',map_location='cpu',weights_only=True)
    m=Multi();m.load_state_dict(ck['model'])
    return m.eval()
@torch.inference_mode()
def infer(m,z,box,visual,stride=4):
    x=torch.tensor(dt.ray(z[:,:,:2],box),dtype=torch.float32)
    s=torch.tensor(z[:,:,2],dtype=torch.float32)
    v=torch.tensor(visual,dtype=torch.float32) if visual is not None else None
    res=torch.zeros(len(s),9)
    for start in range(stride):
        ix=slice(start,None,stride)
        y,h,l,_=m(x[ix][None],s[ix][None],None if v is None else v[ix][None])
        res[ix,:6]=y[0,:,:6]
        res[ix,6:8]=h[0]+l[0]*y[0,:,6:8]*.1
        res[ix,8:9]=(.48+y[0,:,8:9]*.1)/l[0]
    depth=dt.smooth(res[:,8:9],6*stride/4)
    xy=dt.smooth(res[:,6:8],1.6*stride/4)
    loc=torch.cat([xy*depth,depth],-1)/.105
    return (loc-loc[0]).numpy(),dt.rotation(dt.smooth(res[:,:6],1.6*stride/4)).numpy()
if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    ds=dataset()
    log=train(ds,False)+train(ds,True)
    with (HERE/'multi_loss.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['model','step','loss_batch','rot6_abs','relative_depth_abs']);w.writerows(log)
