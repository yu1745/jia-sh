"""A shared six-axis temporal regressor with four frozen RTMPose readouts."""
import json,sys,time,math,os
from pathlib import Path
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'rtm_layers'
torch.set_num_threads(5)
torch.set_float32_matmul_precision('high')
M=25
def geometry(z,crops,score,fov,w=108,h=192):
    # h,w always refer to the unchanged physical sensor, including for a lower crop.
    factor=np.tan(np.deg2rad(fov*.5))*2/h
    px=(z[:,:,:2]-112)/224*crops[:,None,2:]+crops[:,None,:2]
    rays=(px-[w/2,h/2])*[factor,-factor]
    hip=rays[:,11:13].mean(1)
    span=np.linalg.norm(rays[:,5:7].mean(1)-hip,axis=1,keepdims=True).clip(.025,.25)
    rel=(rays-hip[:,None])/span[:,None]
    pairs=[(5,6),(11,12),(1,2),(3,4),(0,3),(0,4),(5,11),(6,12),(11,13),(12,14),(13,15),(14,16),(5,7),(6,8),(7,9),(8,10)]
    a,b=zip(*pairs);diff=rel[:,a]-rel[:,b]
    size=crops[:,2:]*factor
    feet=-rays[:,15:,1].max(1,keepdims=True)
    scale=np.c_[span,size,feet,np.linalg.norm(rays[:,11:13]-rays[:,15:],axis=2)]
    ref=np.median(scale,axis=0).clip(.04,1.4)
    return np.c_[rel.reshape(len(z),-1),diff.reshape(len(z),-1),np.linalg.norm(diff,axis=2),
                 (z[:,:,2]-.8)*3,hip*6,rays.reshape(len(z),-1)*4,(score-.8)*3,
                 scale*3,(scale/ref-1)*4].clip(-6,6).astype('f')

def load(smoke=False):
    jobs=json.loads((H/'jobs.json').read_text());truth=np.load(P/'truth.npy')
    records=[]
    for crop in (False,True):
        for i,c in enumerate(jobs):
            if crop and c['role']=='train' and i%5:continue
            src=P/('crop' if crop else 'full')/f'{i}.npz'
            if smoke and (not src.exists() or i>135):continue
            assert src.exists(),src
            records.append((src,i,c,crop))
    n=len(records);meta=[];bank={};t=time.time()
    for l,(src,i,c,crop) in enumerate(records):
        with np.load(src) as d:
            geom=geometry(d['z'],d['crops'],d['score'],c['fov'])
            if l==0:
                bank={k:np.empty((n,*d[k].shape),'e') for k in 'BCD'}
                bank['x']=np.empty((n,*geom.shape),'f');bank['y']=np.empty((n,M,12),'f')
            for k in 'BCD':bank[k][l]=d[k]
            bank['x'][l]=geom
            bank['y'][l]=truth[i,:,:12]
            meta.append(dict(i=i,id=c['id'],role=c['role'],kind=c['kind'],crop=crop,detected=int(sum(d['score']>.3))))
    assert all(np.isfinite(v).all() for v in [bank['x'],bank['y']])
    print('loaded',n,round(time.time()-t,1),flush=True)
    return {k:torch.from_numpy(a) for k,a in bank.items()},meta

class Layer(nn.Module):
    def __init__(self,mode,dim):
        super().__init__()
        self.mode=mode
        self.stem=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,128))
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU(),nn.Dropout(.12)) for _ in range(4))
        self.conv=nn.ModuleList(nn.Conv1d(128,128,3,padding=d,dilation=d,padding_mode='replicate') for d in (1,2,4,2))
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU(),nn.Linear(128,9))
        if mode!='A':
            m={'B':896,'C':256,'D':768}[mode]
            self.proj=nn.Sequential(nn.LayerNorm(m),nn.Linear(m,24),nn.GELU())
            self.mix=nn.Sequential(nn.Linear(24*(12 if mode=='D' else 17),128),nn.GELU(),nn.Linear(128,128))
    def forward(self,x,v=None):
        a=self.stem(x)
        if self.mode!='A':
            if self.mode=='D':
                v=v.flatten(3).transpose(-1,-2)
            w=self.proj(v)
            if self.mode=='D':
                # Spatial features from all 48 cells, then 2x2 pooling.
                w=w.unflatten(2,(4,2,3,2)).mean((3,5))
            a=a+self.mix(w.flatten(2))
        for b,c in zip(self.blocks,self.conv):
            a=a+c(b(a).transpose(1,2)).transpose(1,2)
        y=self.head(a).float()
        return torch.cat([(y[:,:,:3]-y[:,0:1,:3])*.20,y[:,:,3:]],-1)

def ortho(y):
    a=F.normalize(y[...,:3],dim=-1)
    c=F.normalize(torch.linalg.cross(a,y[...,3:]),dim=-1)
    b=torch.linalg.cross(c,a)
    return torch.stack([a,b,c],-1)

def loss(y,t):
    r=t[:,:,3:].unflatten(-1,(3,3))[:,:,:,:2].transpose(-1,-2).flatten(2)
    e=y[:,:,3:]-r
    dp=(y[:,:,:3]-t[:,:,:3])*5
    return (e.abs().mean()*2+.45*e.diff(dim=1).abs().mean()+.17*dp.abs().mean()
            +.24*dp.diff(dim=1).abs().mean()+.10*(dp[:,4:]-dp[:,:-4]).abs().mean())

def predictions(y):
    return torch.cat([y[:,:,:3],ortho(y[:,:,3:]).flatten(2)],2)
def metrics(p,t):
    r=(p[:,:,3:]*t[:,:,3:]).sum(-1)
    err=torch.rad2deg(torch.acos(((r-1)/2).clamp(-1,1)))
    def yaw(q):return torch.rad2deg(torch.atan2(q[:,:,5],q[:,:,11]))
    ye=(yaw(p)-yaw(t)+180)%360-180
    return torch.stack([err.mean(),ye.abs().mean(),(p[:,:,2]-t[:,:,2]).abs().mean()*1000]).tolist()

def train(mode,seed,bank,meta,steps=1200,batch=24,smoke=False,*,factory=Layer,destination=H):
    torch.manual_seed(seed)
    model=factory(mode,bank['x'].shape[-1]).cuda()
    aux=bank['aux'].cuda() if 'aux' in bank else None
    prefix=f'{mode}{seed}'
    ids={k:np.array([i for i,r in enumerate(meta) if r['role']==k]) for k in ['train','dev','test']}
    # Exactly the same training examples, order, coordinate jitter and dropout masks.
    plan=torch.tensor(np.random.default_rng(seed).choice(ids['train'],(steps,batch)))
    x=bank['x'].cuda();t=bank['y'].cuda()
    device_bank=None;host=None
    if mode!='A':
        if mode in 'BC' and not smoke and torch.cuda.mem_get_info()[0]>bank[mode].nbytes+1350*1024**2:
            device_bank=bank[mode].cuda()
        else:
            host=torch.empty((batch,*bank[mode].shape[1:]),dtype=bank[mode].dtype,pin_memory=True)
    def feed(ix):
        if host is not None:
            torch.index_select(bank[mode],0,ix,out=host[:len(ix)])
            # Synchronous staging keeps the pinned buffer immutable until DMA completes.
            v=host[:len(ix)].cuda()
        ix=ix.cuda()
        if device_bank is not None:v=device_bank[ix]
        if aux is not None:v=(v,aux[ix])
        return x[ix],t[ix],None if mode=='A' else v
    @torch.no_grad()
    def evaluate(role):
        model.eval();out=[]
        for ix in torch.tensor(ids[role]).split(batch):
            xx,tt,v=feed(ix)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=model(xx,v)
            out.append(predictions(z))
        model.train()
        p=torch.cat(out)
        return p,metrics(p,t[ids[role]])
    torch.manual_seed(seed+5000)
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.025,fused=True)
    start=time.time();best=float('inf');history=[];total=0
    for step,ix in enumerate(plan,1):
        xx,tt,v=feed(ix)
        xx=xx+torch.randn_like(xx)*.012
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):y=model(xx,v)
        L=loss(y,tt)
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.param_groups[0]['lr']=.000065+.001335*.5*(1+math.cos(math.pi*step/steps))*min(step/50,1)
        opt.step()
        total=total+L.detach()
        if step%200==0 or step==steps:
            p,vals=evaluate('dev')
            mean=float(total)/(step-(history[-1]['step'] if history else 0));total=0
            assert np.isfinite(mean) and np.isfinite(vals).all()
            history.append(dict(step=step,loss=mean,rot=vals[0],yaw=vals[1],depth=vals[2]))
            print(prefix,step,round(mean,4),np.round(vals,2),round(time.time()-start,1),flush=True)
            if vals[0]<best:
                best=vals[0];state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};chosen=step
    if smoke:return
    model.load_state_dict(state)
    torch.save(dict(state=state,mode=mode,seed=seed,dim=x.shape[2],step=chosen),destination/f'{prefix}.pt')
    p,_=evaluate('test')
    np.save(destination/f'{prefix}.npy',p.cpu().numpy())
    (destination/f'{prefix}.json').write_text(json.dumps(dict(history=history,chosen=chosen,params=sum(q.numel() for q in model.parameters()))))

if __name__=='__main__':
    smoke='--smoke' in sys.argv
    bank,meta=load(smoke)
    if not smoke:(H/'meta.json').write_text(json.dumps(meta))
    for seed in ([203] if smoke else [203,517,941]):
        for mode in 'ABCD':
            if not smoke and (H/f'{mode}{seed}.json').exists():continue
            train(mode,seed,bank,meta,steps=12 if smoke else 1200,smoke=smoke)
            torch.cuda.empty_cache()
