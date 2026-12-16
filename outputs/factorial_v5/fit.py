"""Paired ablation. One shared readout architecture. Only the auxiliary targets differ."""
from dataset import *
import sys,time,copy,math,gc
sys.path.insert(0,str(O/'semantic_v5'))
from train_main import Model,torch,quality,target
from torch import nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
class Net(Model):
    def __init__(self,kind):
        super().__init__()
        dim={'vj':768,'rx':1024}[kind]
        self.actions[-1]=nn.Linear(160,4*38)
        self.six=nn.Sequential(nn.Linear(96,160),nn.GELU(),nn.Linear(160,4*7))
        self.mean=torch.zeros(dim);self.inv=torch.ones(dim)
        self.spatial[0].channels[0]=nn.Linear(dim,32)
        self.projection=torch.linalg.qr(torch.randn(dim,160))[0]
    def forward(self,x,hide=None,second=True):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=(x.float()-self.mean)*self.inv
            if hide is not None:
                pooled=raw.mean(2)
                rec=F.normalize(((pooled-pooled.mean(1,keepdim=True))@self.projection).float(),dim=-1)
                raw=raw.masked_fill(hide[:,:,None,None],0)
            h=self.spatial(raw)
            if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
            z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
            p=self.actions(z).reshape(-1,240,38).float()
            loss=0.
            if hide is not None:
                e=1-(F.normalize(self.restore(z).float(),dim=-1)*rec).sum(-1)
                loss=(e*hide).sum()/hide.sum().clamp_min(1)
            axes=None
            if second:
                a=self.six(z).reshape(-1,240,7).float()
                axes=torch.cat([a[:,:,:5],F.normalize(a[:,:,5:]+p[:,:,36:],dim=-1,eps=1e-5)],-1)
        return p,axes,z.float(),loss
def read(kind,indices):
    dim=768 if kind=='vj' else 1024
    x=torch.empty((len(indices),60,84,dim),dtype=torch.float16)
    a=x.numpy()
    extra={k:np.load(V/f'{k}.npy',mmap_mode='r') for k in ('extra','back','sides')} if kind=='vj' else {}
    def load(pair):
        pos,i=pair
        if kind=='rx':v=np.load(rxpath(i))
        elif i<L:v=np.load(vj[i])
        else:v=extra[keys[i]][source[i]]
        a[pos]=v.reshape(60,84,dim)
    with ThreadPoolExecutor(4) as pool:list(pool.map(load,enumerate(indices)))
    return x
def normalize(y):
    mu=y[:N].mean((0,1),dtype=np.float64).astype('f')
    sd=y[:N].std((0,1),dtype=np.float64).astype('f').clip(.02)
    return (y-mu)/sd
def prepare(task):
    d=np.load(P/'targets.npz')
    ix=np.r_[0:D,L:n]
    y=d['truth'][ix].copy()
    aux=normalize(d['xyz'][ix] if task=='geo' else y[:,:,:32])
    channels=aux.shape[-1]
    return (torch.from_numpy(a).cuda() for a in (aux,d['physical'][ix,:,5:],d['quality'][ix],y))
def order(second,steps):
    rng=np.random.default_rng(1303)
    ix=np.concatenate([rng.permutation(N) for _ in range(steps*16//N+1)])[:steps*16].reshape(steps,16)
    if second:
        ex=rng.permutation(np.tile(np.arange(D,D+n-L),steps*4//(n-L)+1))
        ix[:,12:]=ex[:steps*4].reshape(steps,4)
    assert not ((ix>=N)&(ix<D)).any()
    return ix
def train(kind,task,x,second,*,out=None):
    torch.manual_seed(1303)
    if out is None:out=H/f'{kind}_{task}'
    out.mkdir(exist_ok=True)
    label='joint' if second else 'pre'
    t=time.time()
    model=Net(kind)
    if second:model.load_state_dict(torch.load(out/'pre.pt',weights_only=True,map_location='cpu'))
    else:
        z=x[:N:5,::6,::4].float()
        std,mu=torch.std_mean(z,dim=(0,1,2))
        assert torch.isfinite(mu).all()
        model.mean.copy_(mu);model.inv.copy_(std.clamp_min(.005).reciprocal())
    model=model.cuda()
    aux,h,w,y=prepare(task)
    s=target(y)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=[p.detach() for p in model.parameters()]
    dest=list(ema.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=torch.tensor(.00001,device='cuda'),weight_decay=.025,fused=True,capturable=True)
    b=16
    index=torch.empty(b,device='cuda',dtype=torch.long)
    slots=[torch.empty_like(x[:b],pin_memory=True) for i in range(3)]
    ev=[torch.cuda.Event() for i in slots]
    buf=torch.empty_like(x[:b],device='cuda')
    stat=torch.zeros(4,device='cuda')
    torch.manual_seed(1733 if second else 1303)
    def step():
        opt.zero_grad(set_to_none=True)
        mask=(torch.rand((b,30),device='cuda')<.12).repeat_interleave(2,dim=1)
        p,axes,_,ssl=model(buf,mask,second)
        auxloss=((p[:,:,:aux.shape[-1]]-aux[index]).square()*w[index]).mean()
        hd=(p[:,:,36:]-h[index]).square().mean()
        loss=.3*auxloss+.4*hd+.055*ssl
        ax=torch.zeros_like(hd)
        if second:
            goal=s[index];delta=axes-goal
            ax=(delta.square()*(1+1.4*goal.abs())*w[index]).mean()
            change=(delta.diff(dim=1).abs()*torch.minimum(w[index,1:],w[index,:-1])).mean()
            loss=1.3*ax+.24*change+.3*loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        stat.add_(torch.stack([loss,auxloss,hd,ax]).detach())
    best=float('inf');history=[]
    steps=1500 if second else 2125
    for i,ix in enumerate(order(second,steps)):
        slot=i%3
        xs=torch.from_numpy(ix);index.copy_(xs)
        ev[slot].synchronize();torch.index_select(x,0,xs,out=slots[slot])
        buf.copy_(slots[slot],non_blocking=True);ev[slot].record()
        lr=(.00018 if second else .00053)*min((i+1)/100,1)*(.06+.94*math.cos(math.pi*i/(1500 if second else 2500)/2)**2)
        opt.param_groups[0]['lr'].fill_(lr)
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%125==0:
            with torch.no_grad():
                results=[ema(v.cuda(),second=second) for v in x[N:D].split(16)]
                pred=torch.cat([v[0] for v in results])
                ae=(pred[:,:,:aux.shape[-1]]-aux[N:D]).abs().mean().item()
                angle=torch.atan2(pred[:,:,36],pred[:,:,37])
                hp=h[N:D]
                yaw=float(((angle-torch.atan2(hp[:,:,0],hp[:,:,1])).rad2deg()+180).remainder(360).sub(180).abs().mean())
                scores=quality(torch.cat([v[1] for v in results]),y[N:D]).tolist() if second else []
                del results
            row=dict(step=i+1,loss=(stat/125).tolist(),aux_mae=ae,heading=yaw,dev=scores,seconds=time.time()-t)
            assert np.isfinite(row['loss']+[ae,yaw]+scores).all()
            history.append(row)
            print(kind,task,label,i+1,round(row['loss'][0],4),round(yaw,3),np.round(scores,4),round(row['seconds'],1),flush=True)
            stat.zero_()
            if second and scores[-1]<best:
                torch.save(ema.state_dict(),out/'best.pt')
                best=scores[-1]
            if i+1==steps:torch.save(ema.state_dict(),out/f'{label}.pt')
            (out/f'{label}.json').write_text(json.dumps(history,indent=2))
    torch.cuda.synchronize()
def run():
    kind=sys.argv[1]
    assert kind in ('vj','rx')
    t=time.time()
    pre_only='--pre-only' in sys.argv
    x=read(kind,np.arange(D) if pre_only else np.r_[0:D,L:n])
    print('loaded',kind,x.shape,round(time.time()-t,1))
    for task in ('geo','sem'):
        for second in (False,True):
            if pre_only and second:continue
            if (H/f'{kind}_{task}'/('joint.pt' if second else 'pre.pt')).exists():continue
            train(kind,task,x,second)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):run()
