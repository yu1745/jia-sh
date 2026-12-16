"""Relative camera depth from a level fixed camera and a full body track."""
import torch,numpy as np,csv
from torch import nn
from torch.nn import functional as F
import detector_tcn as dt
from multiview import TRAIN,read,HERE,DEVICE

def features(x,s):
    # Robust track scale. Floor distance, torso and leg lengths provide separate observations.
    foot=-x[:,:,15:17,1].amin(-1,keepdim=True)
    ref=foot.median(1,keepdim=True).values.clamp(.045,.22)
    u=x/ref.unsqueeze(-1)
    hip=u[:,:,11:13].mean(2)
    a,b=zip(*[(5,11),(6,12),(11,13),(12,14),(13,15),(14,16),(5,6),(11,12),(5,15),(6,16)])
    lengths=dt.norm(u.index_select(2,dt.pair_index(u.device,a))-u.index_select(2,dt.pair_index(u.device,b))).squeeze(-1)
    torso=dt.norm(u[:,:,5:7].mean(2)-hip)
    legs=(lengths[:,:,2:4]+lengths[:,:,4:6]).mean(-1,keepdim=True)
    head=u[:,:,:5].mean(2)
    neck=dt.norm(head-u[:,:,5:7].mean(2))
    total=dt.norm(head-hip)+legs
    scale=torch.cat([foot/ref,torso,legs,torso+legs,lengths,neck,total,head[:,:,1:]],-1)
    rel=scale-scale.median(1,keepdim=True).values
    pose=torch.cat([u[:,:,5:7],u[:,:,11:17]],2)-hip.unsqueeze(2)
    return torch.cat([rel*6,scale,pose.flatten(2),hip,(s[:,:,11:17]-.8)*2],-1).clamp(-4,4),ref
class VisualDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Linear(58,64)
        self.tcn=nn.ModuleList(nn.Sequential(nn.Conv1d(64,64,5,padding=2*d,dilation=d,padding_mode='replicate'),nn.GELU(),nn.Dropout(.15),nn.Conv1d(64,64,1)) for d in [1,2,4,2])
        self.out=nn.Linear(64,1)
        # The crop is normalized. Use appearance to disambiguate foreshortening,
        # retaining the original image scale in the pose rays.
        self.project=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,32),nn.GELU())
        self.query=nn.Linear(64,64)
        self.pos=nn.Parameter(torch.randn(16,32)*.04)
        self.mix=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,64,bias=False))
    def forward(self,x,s,vis,mask):
        f,ref=features(x,s)
        a=self.stem(f)
        v=self.project(vis)+self.pos
        q=self.query(a).unflatten(-1,(2,32))
        att=(q@v.transpose(-1,-2)/32**.5).softmax(-1)
        u=(att@v).flatten(2)
        a=a+self.mix(torch.cat([u,u-u.mean(1,keepdim=True)],-1))*mask
        a=a.transpose(1,2)
        for block in self.tcn:a=a+block(a)
        return (1+self.out(a.transpose(1,2))*.1)/ref
def train(steps=1200):
    torch.manual_seed(810)
    torch.set_float32_matmul_precision('high')
    rows=[read(k,j,v) for k in TRAIN for j in range(8) for v in range(2)]
    X,S,D=[torch.tensor(np.stack(t),device=DEVICE,dtype=torch.float32) for i,t in enumerate(zip(*rows)) if i in (0,1,4)]
    V=torch.tensor(np.stack([r[-1] for r in rows]),device=DEVICE,dtype=torch.float32)
    for k in (1,3):
        for aug in (False,True):
            x,s,_,_,d=dt.sample(k,aug)
            n=len(x)//25*25
            X,S,D=[torch.cat([a,b[:n].reshape(-1,25,*b.shape[1:])]) for a,b in zip((X,S,D),(x,s,d))]
    # Identical batches, augmentation and dropout for both trials.
    m=VisualDepth().to(DEVICE)
    import copy
    baseline=copy.deepcopy(m)
    opt=torch.optim.AdamW(list(m.parameters())+list(baseline.parameters()),lr=.002,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    B,T=32,25
    def rand():return torch.rand(B,1,1,device=DEVICE)*2-1
    t=torch.linspace(-1,1,T,device=DEVICE)[None,:,None]
    log=[]
    for step in range(steps):
        ix=torch.cat([torch.randint(len(V),(B//2,),device=DEVICE),torch.randint(len(V),len(X),(B//2,),device=DEVICE)])
        x,s,d=X[ix],S[ix],D[ix]
        # Weak perspective augmentation: preserve motion, vary distance and add approach/recession.
        target=d+rand()*1.25+rand()**5*1.1*t+rand()**5*.42*torch.sin(t*4+rand()*3)
        x=x*(d/target).unsqueeze(-1)
        x=x+torch.cat([rand()*.05,rand()*.004],-1).unsqueeze(2)+torch.randn_like(x)*.00055
        s=s+torch.randn_like(s)*.025
        v=V[ix[:B//2]]
        mask=(torch.rand(B//2,1,1,device=DEVICE)>.12).float()
        mask=F.pad(mask,(0,0,0,0,0,B//2))
        v=torch.cat([v,torch.zeros_like(v)])
        opt.zero_grad(set_to_none=True)
        seed=step+927
        for model,name,use in [(baseline,'matched',0),(m,'visual',1)]:
            torch.manual_seed(seed)
            y=model(x,s,v,mask*use)
            e=y-target
            centered=(e-e.mean(1,keepdim=True)).abs().mean()
            speed=e.diff(dim=1).abs().mean()
            loss=.35*e.abs().mean()+centered+1.2*speed+.45*(e[:,6:]-e[:,:-6]).abs().mean()+.25*(y.std(1)-target.std(1)).abs().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if step==0 or (step+1)%200==0:
                row=[name,step+1,loss.item(),centered.item(),speed.item()]
                log.append(row);print(row,flush=True)
        opt.step();sched.step()
    for model,name in [(baseline,'matched'),(m,'visual')]:
        torch.save(model.state_dict(),HERE/f'depth_{name}.pt')
    with open(HERE/'visual_depth_loss.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['mode','step','loss','centered','speed']);w.writerows(log)
@torch.inference_mode()
def infer(z,box,vis,stride=4,mode="visual",model=None):
    m=model
    if m is None:
        m=VisualDepth();m.load_state_dict(torch.load(HERE/f'depth_{mode}.pt',map_location='cpu',weights_only=True))
    m.eval()
    x=torch.tensor(dt.ray(z[:,:,:2],box),dtype=torch.float32)
    s=torch.tensor(z[:,:,2],dtype=torch.float32)
    v=torch.as_tensor(vis,dtype=torch.float32)
    assert v.shape==(len(z),16,384)
    # Overlap windows to keep the temporal scale matched to training.
    total=torch.zeros(len(s),1);weight=torch.zeros_like(total)
    for start in range(stride):
        idx=torch.arange(start,len(s),stride)
        n=min(25,len(idx))
        ix=idx.unfold(0,n,1)
        w=torch.hann_window(n+2,periodic=False)[1:-1,None]
        for batch in ix.split(32):
            y=m(x[batch],s[batch],v[batch],float(mode in ("visual","fov")))
            total.index_add_(0,batch.flatten(),(y*w).flatten(0,1))
            weight.index_add_(0,batch.flatten(),w.expand(len(batch),-1,-1).flatten(0,1))
    p=dt.smooth(total/weight.clamp_min(1e-6),1.25*stride)
    return ((p-p[0])/.105).numpy().ravel()
if __name__=='__main__':train()
