"""Two independent frozen-E probes. H/I: metric depth. J/K: orientation residual."""
from recover_cache import R,C,P,H,np,torch,json,time,sys
from train import ortho,nn,F
SEEDS=(203,517,941)
class Head(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.depth=mode in 'HI'
        self.main=nn.Sequential(nn.Linear(218,128),nn.GELU(),nn.Linear(128,96))
        self.extra=nn.Sequential(nn.LayerNorm(952),nn.Linear(952,96),nn.GELU(),nn.Linear(96,96))
        self.rel=nn.Linear(63,96,bias=False)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(96),nn.Linear(96,96),nn.GELU(),nn.Dropout(.16)) for _ in range(4))
        self.conv=nn.ModuleList(nn.Conv1d(96,96,3,padding=d,dilation=d,padding_mode='replicate') for d in (1,2,4,2))
        self.out=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,96),nn.GELU(),nn.Linear(96,1 if self.depth else 6))
        self.skip=nn.Linear(36,1,bias=False)
        nn.init.zeros_(self.skip.weight)
    def forward(self,x):
        geom=x[:,:,9:72]
        a=self.main(x[:,:,:218])+self.extra(x[:,:,218:])+self.rel(geom-geom.mean(1,keepdim=True))
        for b,c in zip(self.blocks,self.conv):a=a+c(b(a).transpose(1,2)).transpose(1,2)
        y=self.out(a).float()
        if self.depth:
            z=.18*y.squeeze(-1)+self.skip(geom[:,:,27:]).float().squeeze(-1)
            return z-z[:,:1]
        return x[:,:,3:9]+.35*y

def load():
    meta=json.loads((R/'meta.json').read_text())
    x=torch.from_numpy(np.concatenate([np.load(C/(n+'.npy')) for n in ('full','crop','hard')])).cuda()
    t=torch.from_numpy(np.load(P/'truth.npy')[[r['i'] for r in meta],:,:12]).cuda()
    assert len(x)==len(t) and torch.isfinite(x).all()
    ids={role:np.array([j for j,r in enumerate(meta) if r['role']==role and r['kind']=='full']) for role in ['train','dev','test']}
    for role,ix in list(ids.items()):
        sub=[np.array([j for j,r in enumerate(meta) if r['role']==role and r['kind']==k]) for k in ('full','crop','hard')]
        for b in sub:
            if len(b):assert [meta[j]['i'] for j in b]==list(ix)
        ids[role]=np.stack(sub[:2] if role=='train' else sub)
    return x,t,ids

def rot6(r):return r[...,:,:2].transpose(-1,-2).flatten(-2)
def objective(p,t,teacher,mode):
    if mode in 'HI':
        z=t[:,:,2];e=(p-z)*5
        # Position, 133 ms and 533 ms displacements. Same losses in both arms.
        l=e.abs().mean()+.65*e.diff(dim=1).abs().mean()+.55*(e[:,4:]-e[:,:-4]).abs().mean()
        if mode=='I':
            target=z.std(1,unbiased=False);mag=p.std(1,unbiased=False)
            # Penalize undershooting large motions without rewarding oscillation on still clips.
            l=l+.65*abs(mag-target).mean()*5+.35*F.relu(target-mag).mean()*5+.15*F.smooth_l1_loss(e,torch.zeros_like(e),beta=.6)
        return l
    r=t[:,:,3:].unflatten(-1,(3,3))
    gt=rot6(r)
    e=p-gt
    l=2*e.abs().mean()+.4*e.diff(dim=1).abs().mean()
    if mode=='K':
        n=len(p)//2
        # A detached full-view teacher never sees the cropped frames.
        good=(((teacher*r[:n]).sum((-2,-1))-1)*.5>.91).float()
        l=l+.65*(good[:,:,None]*(p[n:]-rot6(teacher)).abs()).mean()
    return l

@torch.no_grad()
def predict(net,x,idx):
    net.eval()
    out=[]
    for u in idx.split(64):
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x[u])
        out.append(p if net.depth else ortho(p).flatten(2))
    net.train()
    return torch.cat(out)

def train(mode,seed,bank,steps=1200):
    x,t,ids=bank
    depth=mode in 'HI'
    torch.manual_seed(seed)
    model=Head(mode).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.025,fused=True)
    rng=np.random.default_rng(seed)
    ix=ids['train'];order=rng.integers(len(ix[0]),size=(steps,16))
    if mode=='I':
        dz=t[ix[0],:,2];big=np.flatnonzero(((dz.amax(1)-dz.amin(1))>.35).cpu().numpy())
        order[:,:5]=rng.choice(big,(steps,5))
    batches=torch.from_numpy(np.concatenate([a[order] for a in ix],axis=1)).cuda()
    dev=torch.from_numpy(ids['dev'].reshape(-1)).cuda()
    test=torch.from_numpy(ids['test'].reshape(-1)).cuda()
    log=[];best=float('inf');start=time.time();total=0
    torch.manual_seed(seed+5000)
    for step,ind in enumerate(batches.unbind(),1):
        xx=x[ind];tt=t[ind]
        teacher=ortho(xx[:16,:,3:9]) if mode=='K' else None
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(xx)
        l=objective(p,tt,teacher,mode)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.param_groups[0]['lr']=.00005+.00115*.5*(1+np.cos(np.pi*step/steps))*min(step/50,1.)
        opt.step()
        total=total+l.detach()
        if step%200==0 or step==steps:
            a=predict(model,x,dev)
            if depth:
                e=(a-t[dev,:,2])*1000
                mae=e.abs().mean(1)
                val=mae+.6*abs(e[:,4:]-e[:,:-4]).mean(1)
            else:
                mae=torch.rad2deg(torch.acos((((a*t[dev,:,3:]).sum(-1)-1)/2).clamp(-1,1))).mean(1)
                val=mae
            score=val.mean().item();assert np.isfinite(score)
            groups=mae.view(3,-1).mean(1).tolist()
            log.append(dict(step=step,loss=total.item()/(step-(log[-1]['step'] if log else 0)),score=score,mae=groups))
            total=0
            if score<best:
                best=score;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};chosen=step
            print(mode,seed,step,np.round(groups,2),round(time.time()-start,1),flush=True)
    if steps<1200:return
    model.load_state_dict(weights)
    for name,ids2 in [('dev',dev),('test',test)]:
        np.save(R/f'{mode}{seed}_{name}.npy',predict(model,x,ids2).cpu().numpy())
    torch.save(weights,R/f'{mode}{seed}.pt')
    (R/f'{mode}{seed}.json').write_text(json.dumps(dict(mode=mode,seed=seed,score=best,step=chosen,log=log,params=sum(v.numel() for v in model.parameters()))))

if __name__=='__main__':
    bank=load()
    print('feature bank',bank[0].shape,flush=True)
    for seed in SEEDS:
        for mode in 'HIJK':
            if not (R/f'{mode}{seed}.json').exists():train(mode,seed,bank)
