from windows import *
import math,torch,torch.nn as nn
channels=[2,13,15,7,0,21]
keys=list(lab['names'][channels])+['relative_x']
def relative(i):
    c=jobs[i]
    with np.load(W/f'semantic_v4/rig/{i}.npz') as r:
        k=int(r['offset']);j=r['j'][k:k+240].astype(float)
    co,si=np.cos(c['theta']),np.sin(c['theta'])
    d=c['distance']-j[:,:,0]*si-j[:,:,2]*co
    x=(j[:,:,0]*co-j[:,:,2]*si-c['offset'])/d
    y=(j[:,:,1]-c['height'])/d
    def gap(v):return v[:,11:13].mean(1)-v[:,5:7].mean(1)
    scale=np.median(np.hypot(gap(x),gap(y)))
    u=gaussian_filter1d(gap(x),1.3,mode='nearest')
    return np.clip((u-gaussian_filter1d(u,13.2,mode='nearest'))/max(scale*.18,.001),-1,1)
def targets():
    aux=np.stack([relative(i) for i in rows]).astype('f')
    np.save(P/'relative.npy',aux)
    return np.concatenate([lab['labels'][:,:,channels],aux[:len(ids),:,None]],-1).astype('f')

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU())
        self.conv=nn.Conv1d(128,128,3,padding=d,dilation=d)
        self.drop=nn.Dropout(.12)
    def forward(self,h):
        return h+self.drop(self.conv(self.net(h).transpose(1,2)).transpose(1,2))
class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(768))
        self.register_buffer('inv',torch.ones(768))
        self.visual=nn.Sequential(nn.Linear(768,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(.10))
        self.reduce=nn.Sequential(nn.Linear(48*9,128),nn.LayerNorm(128),nn.GELU())
        self.delta=nn.Linear(256,128)
        self.seq=nn.Sequential(*[Block(d) for d in (1,2,4,8)],
            *[nn.TransformerEncoderLayer(128,4,320,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.read=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128),nn.GELU(),nn.Linear(128,4*len(keys)))
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.reduce(self.visual((x.float()-self.mean)*self.inv).flatten(2))
            dh=torch.cat([h[:,1:],h[:,-1:]],1)-torch.cat([h[:,:1],h[:,:-1]],1)
            p=self.read(self.seq(self.delta(torch.cat([h,dh],2))))
        return p.float().reshape(-1,240,len(keys)).clamp(-1,1)
@torch.no_grad()
def predict(net,x):
    net.eval()
    return torch.cat([net(a.cuda()) for a in x.split(24)])
def metrics(p,t):
    p,t=p.flatten(0,1),t.flatten(0,1)
    a,b=p.abs()>=.35,t.abs()>=.35
    f=2*(a&b&(p*t>0)).sum(0)/(a.sum(0)+b.sum(0)).clamp_min(1)
    corr=torch.nn.functional.cosine_similarity(p-p.mean(0),t-t.mean(0),dim=0)
    mae=(p-t).abs().mean(0)
    return dict(score=float((corr[:6]+f[:6]-mae[:6]).mean()),corr=corr.tolist(),f1=f.tolist(),mae=mae.tolist())
def train():
    torch.manual_seed(917);torch.backends.cuda.matmul.allow_tf32=True
    assert np.array_equal(np.load(P/'order.npy'),rows)
    y=torch.from_numpy(targets()[:D]).cuda()
    x=torch.from_numpy(np.load(P/'features.npy',mmap_mode='r')[:D].copy()).cuda()
    net=Local().cuda()
    std,mu=torch.std_mean(x[:N:5,::5].float(),dim=(0,1,2))
    net.mean.copy_(mu);net.inv.copy_(std.clamp_min(.01).reciprocal())
    count=2000
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.04,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0006,total_steps=count,pct_start=.075,cycle_momentum=False)
    print(N,D,len(ids)-D,keys,sum(p.numel() for p in net.parameters()))
    history=[];best=-1e9;t=time.time()
    for step in range(1,count+1):
        net.train()
        ix=torch.randint(0,N,(24,),device='cuda')
        goal=y[ix];q=net(x[ix])
        e=q-goal
        loss=(e.square()*(1+5*goal.abs())).mean()+.4*(e[:,4:]-e[:,:-4]).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sch.step()
        if step%100==0 or step==1:
            result=metrics(predict(net,x[N:]),y[N:])
            history.append(dict(step=step,loss=float(loss.detach()),**result))
            print(step,round(time.time()-t,1),round(float(loss.detach()),4),round(result['score'],3),np.round(result['f1'],3))
            if result['score']>best:
                torch.save(net.state_dict(),H/'best.pt')
                best=result['score']
            (H/'history.json').write_text(json.dumps(history,indent=2))
    print('selected',max(history,key=lambda r:r['score'])['step'])
if __name__=='__main__':train()
