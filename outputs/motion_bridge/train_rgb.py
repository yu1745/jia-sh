"""RGB-only inference. Frozen V2 V-JEPA grid -> temporal net -> continuous motion code."""
from evaluate_motion import *
import argparse,copy
class RGB(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid=nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,192),nn.GELU())
        self.h=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,96),nn.GELU())
        self.mix=nn.Sequential(nn.Linear(288,192),nn.LayerNorm(192))
        self.conv=nn.Sequential(nn.Conv1d(192,192,3,padding=1),nn.GELU(),nn.Conv1d(192,192,3,padding=1))
        self.context=nn.Sequential(*[nn.TransformerEncoderLayer(192,6,512,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.out=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,48),nn.LayerNorm(48,elementwise_affine=False))
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.mix(torch.cat([self.grid(x[:,:,160:].float()),self.h(x[:,:,:160].float())],-1))
            h=h+self.conv(h.transpose(1,2)).transpose(1,2)
            return self.out(self.context(h)).float()
def load_rgb(name):
    m=RGB().cuda()
    m.load_state_dict(torch.load(HERE/f'{name}.pt',weights_only=True))
    return m.requires_grad_(False).eval()
@torch.no_grad()
def dataset(sfx='',pca=False):
    rgb_suffix='_pca' if pca else ''
    q=frozen(f'teacher{sfx}.pt')
    pose=load2(f'robust{sfx}.pt')
    x=torch.tensor(np.load(P/f'rgb{rgb_suffix}.npy'),device=D)
    d=directions(semantic_motion())
    y=torch.cat([q.tokens(a) for a in d.split(64)])
    yy=torch.cat([y,y[-65:],y[-65:]],0)
    j,xy,c,v,src,good,seq,keys=paired()
    pairs=np.load(P/f'paired_rgb{rgb_suffix}.npz')
    assert np.array_equal(keys,pairs['keys'])
    real=torch.tensor(pairs['rgb'],device=D)
    pseudo=pose(inputs2(xy,c))
    ref=q.tokens(directions(j))
    # A token requires all 4 frames to be reliably detected. Exclude padding.
    keep=good.reshape(-1,60,4).all(2)
    assert np.all(seq[:42]<=6) and np.all(seq[42:]>6)
    return x,yy,real,pseudo,keep,ref,v.reshape(-1,60,4).all(2)
def run(a):
    t=time.time()
    x,y,r,pseudo,keep,ref,v=dataset(a.suffix,a.pca)
    torch.manual_seed(a.seed)
    model=RGB().cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=list(model.parameters());dest=list(ema.parameters())
    lr=torch.tensor(.0001,device=D)
    opt=torch.optim.AdamW(src,lr=lr,weight_decay=.03,betas=(.9,.97),fused=True,capturable=True)
    total=torch.zeros((),device=D)
    seq=np.load(P/'emokine.npz')['seq']
    visible=torch.tensor(np.load(P/'emokine.npz')['visible'],device=D).reshape(-1,60,4).all(2)
    if a.fold>=0:
        assert not a.suffix, 'folds require the VMD-only teacher'
        split=(seq-1)%3
        idx=np.r_[np.flatnonzero(split!=a.fold),np.flatnonzero(split==a.fold)]
        assert not set(seq[idx[:42]])&set(seq[idx[42:]])
        r,pseudo,keep,ref,v,visible=[data[idx] for data in (r,pseudo,keep,ref,v,visible)]
    extra=r[:42]
    target=pseudo[:42]
    confidence=keep[:42]
    if a.mode in ('few','hybrid','limited'):
        assert a.fold>=0
        names=np.load(P/'emokine.npz')['keys'][idx][:42]
        chosen=np.flatnonzero([k.endswith('_neutral') for k in names])
        assert len(chosen)==6 and len(set(seq[idx][chosen]))==6
        others=np.setdiff1d(np.arange(42),chosen)
        anchors=r[chosen];sensor=ref[chosen];valid=v[chosen]
        extra=r[others];target=pseudo[others];confidence=keep[others]
        if a.mode=='few':
            extra=anchors;target=sensor;confidence=valid
        if a.mode=='limited':
            extra=x[:1764];target=y[:1764];confidence=torch.ones_like(target[...,0],dtype=torch.bool)
    if a.mode=='shuffled':
        target=target.roll(17,1)
        confidence=confidence.roll(17,1)
    if a.mode=='sensor':
        target=ref[:42]
        confidence=v[:42]
    if a.mode=='all':
        confidence=visible[:42]
    if a.mode=='synth':
        extra=x[:1764];target=y[:1764];confidence=torch.ones_like(target[...,0],dtype=torch.bool)
    if a.mode=='confidence_control':
        extra=x[:1764];target=y[:1764]
    def step():
        opt.zero_grad(set_to_none=True)
        i=torch.randint(1764,(32,),device=D)
        ix=torch.randint(len(extra),(8,),device=D)
        ic=torch.randint(42,(8,),device=D) if a.mode=='confidence_control' else ix
        b=torch.cat([x[i],extra[ix]])
        t=torch.cat([y[i],target[ix]])
        w=torch.cat([torch.ones_like(t[:32,:,0]),confidence[ic].float()])
        if a.mode in ('hybrid','limited'):
            # Last four examples always use the exact same sensor anchor indices in both arms.
            ix2=torch.randint(6,(4,),device=D)
            b=torch.cat([b[:-4],anchors[ix2]])
            t=torch.cat([t[:-4],sensor[ix2]])
            w=torch.cat([w[:-4],valid[ix2].float()])
        z=model(b)
        diff=z-t
        if a.mode=='hybrid':
            m=w[32:36,:,None]
            bias=(diff[32:36]*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
            diff=torch.cat([diff[:32],diff[32:36]-bias,diff[36:]])
        if a.mode=='relative':
            m=w[32:,:,None]
            bias=(diff[32:]*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
            diff=torch.cat([diff[:32],diff[32:]-bias])
        err=diff.square().mean(-1)
        dw=w[:,1:]*w[:,:-1]
        loss=(err*w).sum()/w.sum()+.35*((change(z-t)[:,1:]).square().mean(-1)*dw).sum()/dw.sum()
        loss.backward()
        nn.utils.clip_grad_norm_(src,1.)
        opt.step()
        total.add_(loss.detach())
    log=[];best=1e6
    name=f'rgb_{a.mode}{a.suffix}_{a.seed}'
    if a.pca:name='pca_'+name
    if a.fold>=0:name=f'fold{a.fold}_'+name
    print(name,'real tokens available',keep[:42].sum().item(),'/2520',flush=True)
    for i in range(a.steps):
        lr.fill_(.00055*min((i+1)/100,1)*(.05+.95*math.cos(math.pi*i/a.steps/2)**2))
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%200==0:
            with torch.no_grad():
                dev=alignment(ema(x[1764:1806]),y[1764:1806]).item()
                realdev=(ema(r[42:49])-ref[42:49]).square().mean(-1)[v[42:49]].mean().item() if a.fold<0 else 0.
            loss=total.item()/200;total.zero_()
            assert np.isfinite([loss,dev,realdev]).all()
            if dev<best:
                torch.save(ema.state_dict(),HERE/(name+'.pt'));best=dev
            log.append(dict(step=i+1,loss=loss,dev=dev,realdev=realdev,seconds=round(time.time()-t,2)))
            (HERE/(name+'.json')).write_text(json.dumps(dict(args=vars(a),log=log),indent=2))
            if (i+1)%800==0:print(name,i+1,round(loss,4),round(dev,4),round(realdev,4),round(time.time()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',nargs='+',choices=['synth','pseudo','shuffled','sensor','all','confidence_control','relative','hybrid','limited','few'])
    p.add_argument('--fold',type=int,default=-1,choices=[-1,0,1,2])
    p.add_argument('--pca',action='store_true')
    p.add_argument('--seed',type=int,default=125)
    p.add_argument('--suffix',default='')
    p.add_argument('--steps',type=int,default=2400)
    a=p.parse_args()
    modes=a.mode
    for a.mode in modes:
        with torch.cuda.stream(torch.cuda.Stream()):run(a)
