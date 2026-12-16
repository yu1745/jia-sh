"""Isolated full-frame frozen backbone comparison with freshly initialized V5 heads."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'semantic_v5'))
from train_main import Model, torch, np, read, J, math, time, copy, json, names, mix, decode, quality, target, W, P, cfg, K, actions
CACHE=W/'resnext_probe'
def bank(mode,lo,hi):
    rows=np.load(P/'labels.npz')['source_rows']
    if mode in ('resnext','resnext4'):
        assert np.array_equal(rows,np.load(CACHE/'rows.npy'))
        return torch.from_numpy(np.load(CACHE/f'{mode}.npy',mmap_mode='r')[lo:hi].copy())
    assert mode=='vjepa'
    chunks=[np.load(W/f'jepa/{k}.npy',mmap_mode='r') for k in ('train','dev','full','full02','full04')]
    assert [len(x) for x in chunks]==[1764,42,65,65,65]
    out=torch.empty((hi-lo,60,84,768),dtype=torch.float16)
    arr=out.numpy()
    for i,k in enumerate(rows[lo:hi]):
        for a in chunks:
            if k<len(a):
                arr[i]=a[k];break
            k-=len(a)
    return out
class Align(torch.nn.Module):
    def forward(self,v):
        x=v.reshape(-1,6,4,32).permute(0,3,1,2)
        return torch.nn.functional.interpolate(x,size=(12,7),mode='bilinear',align_corners=False).permute(0,2,3,1).reshape(len(v),60,84,32)
def make(mode):
    torch.manual_seed(1303)
    model=Model()
    dim={'resnext':1024,'resnext4':2048,'vjepa':768}[mode]
    # Only the input projection, feature statistics and fixed SSL projection require a width change.
    model.mean=torch.zeros(dim)
    model.inv=torch.ones(dim)
    model.spatial[0].channels[0]=torch.nn.Linear(dim,32)
    if mode=='resnext4':model.spatial[0].channels.append(Align())
    model.projection=torch.linalg.qr(torch.randn(dim,160))[0]
    torch.manual_seed(773)
    return model.cuda()
def measure(p,y):
    with torch.no_grad():
        score=quality(decode(p,model_mix),y).tolist()
        u=actions(p)[:,:,:K].flatten(0,1)
        v=y[:,:,:K].flatten(0,1)
        a,b=u.abs()>=.35,v.abs()>=.35
        f=2*(a&b&(u*v>0)).sum(0)/(a.sum(0)+b.sum(0)).clamp_min(1)
        corr=torch.nn.functional.cosine_similarity(u-u.mean(0),v-v.mean(0),dim=0)
        mae=(u-v).abs().mean(0)
        fp=(a&(v.abs()<.1)).sum(0)/(v.abs()<.1).sum(0).clamp_min(1)
        ix=[13,7,2,15]
        utility=float((f[ix]+.4*corr[ix]-.5*fp[ix]).mean()+.5*f.mean()-2*mae.mean())-4*score[-1]
        return dict(dev=score,f1=f.tolist(),mae=mae.tolist(),corr=corr.tolist(),quiet_fp=fp.tolist(),utility=utility)


def main():
    global model_mix
    mode=sys.argv[1]
    assert mode in ('resnext','resnext4','vjepa')
    HERE=ROOT/mode; HERE.mkdir(exist_ok=True)
    t=time.time()
    data=np.load(P/'labels.npz')
    assert np.array_equal(data['names'],names)
    N,D=int(data['train_end']),int(data['dev_end'])
    assert N==1196 and D-N==42 and len(data['idx'])-D==195
    assert not set(data['ids'][:N])&set(data['ids'][N:])
    assert np.array_equal(np.float32([r['mix'] for r in cfg['rules'].values()]),mix)
    assert np.array_equal(data['source_rows'][:N],np.load(P/'all.npz')['keep'])
    print(mode,'train/dev/test',N,D-N,len(data['idx'])-D,torch.cuda.get_device_name(),flush=True)
    y=torch.from_numpy(data['labels'][:D]).cuda()
    assert (decode(y[...,:K+2],torch.tensor(mix,device='cuda'))-target(y)).abs().max()<.0001
    x=bank(mode,0,D)
    b=16
    steps=2500
    model=make(mode)
    model_mix=model.mix
    z=x[:N:5,::6,::4].cuda().float()
    assert torch.isfinite(z).all()
    std,mu=torch.std_mean(z,dim=(0,1,2))
    model.mean.copy_(mu);model.inv.copy_(std.clamp_min(.005).reciprocal())
    del z
    assert np.array_equal(data['source_rows'][:N],np.load(W/'v4_data_audit/order.npz')['source_rows'])
    weights=torch.from_numpy(np.load(W/'v4_data_audit/weights.npy')).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=[p.detach() for p in model.parameters()]
    dest=list(ema.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=torch.tensor(.00001,device='cuda'),weight_decay=.025,fused=True,capturable=True)
    index=torch.empty(b,device='cuda',dtype=torch.long)
    slots=[torch.empty_like(x[:b],pin_memory=True) for i in range(3)]
    ev=[torch.cuda.Event() for i in slots]
    buf=torch.empty_like(x[:b],device='cuda')
    coeff=torch.tensor([2.,.35,1.3,.24,.055],device='cuda')
    stat=torch.zeros(5,device='cuda')
    print('loaded',len(x),sum(p.numel() for p in model.parameters()),time.time()-t,flush=True)
    factor=torch.ones(K,device='cuda')
    factor[[13,7,2,15]]=torch.tensor([7.,5.,2.5,1.3],device='cuda')
    def enhanced(x,t,mask,w):
        q,ssl=model(x,mask)
        goal=t[:,:,:K]
        delta=q[:,:,:K]-goal
        mag=goal.abs()
        mult=1+3*mag+(factor-1)*mag.clamp(max=.5)*3
        rule=(delta.square()*mult*factor*w).mean()
        base=(q[:,:,K:]-t[:,:,K:K+2]).square().mean()
        e=decode(q,model.mix)-target(t)
        valid=w.amin(-1,keepdim=True)
        a=(e.square()*(1+1.4*target(t).abs())*valid).mean()
        diff=(e.diff(dim=1).abs()*torch.minimum(valid[:,1:],valid[:,:-1])).mean()
        return torch.stack([rule,base,a,diff,ssl])
    def step():
        opt.zero_grad(set_to_none=True)
        mask=(torch.rand((b,30),device='cuda')<.12).repeat_interleave(2,dim=1)
        losses=enhanced(buf,y[index],mask,weights[index])
        torch.dot(losses,coeff).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        stat.add_(losses.detach())
    rng=np.random.default_rng(1303)
    order=np.concatenate([rng.permutation(N) for _ in range(steps*b//N+1)])[:steps*b].reshape(steps,b)
    best=-float('inf')
    log=[]
    for i,ix in enumerate(order):
        slot=i%3
        xs=torch.from_numpy(ix)
        index.copy_(xs)
        ev[slot].synchronize()
        torch.index_select(x,0,xs,out=slots[slot])
        buf.copy_(slots[slot],non_blocking=True);ev[slot].record()
        lr=.00053*min((i+1)/100,1)*(.06+.94*math.cos(math.pi*i/steps/2)**2)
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
                pred=torch.cat([ema(v.cuda())[0] for v in x[N:D].split(b)])
                details=measure(pred,y[N:D]);scores=details['dev']
            r=dict(step=i+1,loss=(stat@coeff).item()/125,pieces=(stat/125).tolist(),
                   **details,seconds=time.time()-t)
            assert np.isfinite(scores+[r['loss']]).all()
            print(i+1,round(r['loss'],5),[round(a,4) for a in scores],round(r['seconds'],1),np.round(np.array(r['f1'])[[13,7,2,15]],3),round(r['utility'],4),flush=True)
            stat.zero_()
            if r['utility']>best:
                torch.save(ema.state_dict(),HERE/'next.pt')
                (HERE/'next.pt').replace(HERE/'best.pt')
                best=r['utility']
            log.append(r)
            (HERE/'history.json').write_text(json.dumps(log,indent=2))
    print('done',best,torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()






