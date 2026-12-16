"""Learn continuous movement targets with no authored actions, images or supervised labels."""
from corpus import *
import torch,time
from torch import nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
PARTS=('trunk','lower','left_arm','right_arm')
# VMD rotation, relative foot control and movement, not camera coordinates.
def describe(a):
    assert len(a)%4==0
    f=len(a)
    def rot(off):
        return Rotation.from_quat(a[:,off:off+4]).as_matrix().astype('f')
    def six(m):return m[:,:,:2].reshape(f,6)
    inv=lambda m:m.transpose(0,2,1)
    def local(m,v):return (inv(m)@v[:,:,None])[:,:,0]
    pelvis=rot(13);spine=rot(17)
    relative=inv(pelvis)@spine
    du=inv(pelvis[:-1])@pelvis[1:]
    omega=Rotation.from_matrix(du).as_rotvec()*30.
    velocity=local(pelvis[:-1],np.diff(a[:,10:13],axis=0)*3.15)
    trunk=np.column_stack([six(relative),six(rot(21)),np.vstack((omega,omega[-1:])),np.vstack((velocity,velocity[-1:]))])
    legs=np.column_stack([six(rot(k)) for k in (49,76)]+[local(pelvis,.105*(a[:,k:k+3]-a[:,10:13])) for k in (53,80)])
    arms=[np.column_stack([six(rot(k)) for k in (start,start+4,start+8)]) for start in (33,60)]
    x=np.stack([trunk,legs,*arms],axis=1).astype('f')
    return x.reshape(-1,4,4,18).mean(1).transpose(1,0,2).copy()

def inputs(keys):
    for k in keys:
        for lo,hi in [(0,len(raw(k)))]:
            if hi<240:continue
            u=describe(raw(k)[lo:hi//4*4])
            for start in range(0,u.shape[1]-59,60):yield k,u[:,start:start+60]

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,4,1,18))
        self.register_buffer('sd',torch.ones(1,4,1,18))
        # Grouped layers are independent across body regions. Each step sees 15 tubelets.
        def conv(i,o,s=1,d=1):return nn.Conv1d(i*4,o*4,s,padding=(s//2)*d,dilation=d,groups=4)
        self.enc=nn.Sequential(conv(37,32,3),nn.GELU(),conv(32,32,3,2),nn.GELU(),
                               conv(32,24,3,4),nn.GELU(),conv(24,8))
        self.dec=nn.Sequential(conv(8,40),nn.GELU(),conv(40,40,3),nn.GELU(),conv(40,54))
    def standard(self,x):return ((x-self.mean)/self.sd).clamp(-5,5)
    def encode(self,x,hide=None):
        v=torch.diff(x,dim=2,prepend=x[:,:,:1])
        if hide is None:hide=torch.zeros_like(x[:,:,:,:1],dtype=torch.bool)
        v=v.masked_fill(hide|hide.roll(1,2),0)
        a=torch.cat([x.masked_fill(hide,0),v,hide.float()],-1)
        return self.enc(a.permute(0,1,3,2).flatten(1,2)).reshape(len(x),4,8,-1).transpose(2,3)
    def loss(self,batch,mask):
        x=self.standard(batch)
        z=self.encode(x,mask)
        pred=self.dec(z.transpose(2,3).flatten(1,2)).reshape(len(x),4,54,-1).transpose(2,3)
        p,v,f=pred.chunk(3,dim=-1)
        recon=F.smooth_l1_loss(p,x,reduction='none',beta=.4)
        speed=F.smooth_l1_loss(v[:,:,1:],x[:,:,1:]-x[:,:,:-1],beta=.4)
        future=F.smooth_l1_loss(f[:,:,:-3],x[:,:,3:],beta=.4)
        return (recon*(1+mask)).mean()+.45*speed+.25*future, (p-x).abs().mean(),x.abs().mean()
    def forward(self,x):return self.encode(self.standard(x))

def load_teacher():
    net=Teacher()
    net.load_state_dict(torch.load(SAVE/'teacher.pt',map_location='cpu',weights_only=True))
    return net.requires_grad_(False).eval()

def fit():
    if (SAVE/'teacher.pt').exists() and (LOG/'teacher.json').exists():return
    torch.manual_seed(1303);torch.set_num_threads(3)
    keys=sorted(allowed)
    rng=np.random.default_rng(1303)
    dev=set(rng.choice(keys,40,replace=False).tolist())
    assert not held.intersection(keys)
    splits=[[],[]]
    for k,a in inputs(keys):splits[int(k in dev)].append(a)
    train,val=[torch.from_numpy(np.stack(rows)) for rows in splits]
    del splits
    val=val[torch.randperm(len(val))[:256]]
    assert torch.isfinite(train).all() and torch.isfinite(val).all()
    m=Teacher()
    sd,mu=torch.std_mean(train,dim=(0,2),keepdim=True)
    m.sd.copy_(sd.clamp_min(.04));m.mean.copy_(mu)
    print('Train',len(train),'check',len(val),'VMD',len(keys)-len(dev),flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.002)
    history=[];t=time.monotonic()
    for i in range(1601):
        if i%100==0:
            with torch.no_grad():
                loss,err,zero=m.loss(val,torch.zeros_like(val[:,:,:,:1],dtype=torch.bool))
                h=dict(step=i,loss=float(loss),mae=float(err),mean_baseline=float(zero),seconds=round(time.monotonic()-t,1))
                history.append(h);print(h,flush=True)
            if i==1600:break
        x=train[torch.randint(len(train),(48,))]
        mask=(torch.rand(48,4,30,1)<.12).repeat_interleave(2,2)
        opt.zero_grad(set_to_none=True)
        loss,_,_=m.loss(x,mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2)
        opt.param_groups[0]['lr']=.00015+.00185*np.cos(np.pi*i/3200)**2
        opt.step()
    assert history[-1]['mae']<history[0]['mae']
    with torch.no_grad():
        codes=torch.cat([m(x) for x in train.split(96)],0)
        sd,mu=torch.std_mean(codes,dim=(0,2),keepdim=True)
        assert sd.min()>.01
        # A continuous 32-vector, no centroids or hard boundaries.
        np.savez(LOG/'norm.npz',mean=mu.numpy(),sd=sd.numpy())
        report=dict(validation_ids=sorted(dev),train_ids=sorted(set(keys)-dev),windows=len(train),
                    parts=PARTS,history=history,std_min=float(sd.min()),parameters=sum(p.numel() for p in m.parameters()))
    tmp=SAVE/'teacher.partial';torch.save(m.state_dict(),tmp);tmp.replace(SAVE/'teacher.pt')
    dump(LOG/'teacher.json',report)

if __name__=='__main__':fit()
