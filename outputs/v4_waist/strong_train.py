from waist import *
OUT=HERE/'strong_kpop'
OUT.mkdir(exist_ok=True)
audit=np.loadtxt(HERE/'quarantine.csv',delimiter=',')
keep=(audit[:,2]==0)&(audit[:,3]<10)

def main():
    t=time.time()
    data=np.load(P/'labels.npz')
    assert np.array_equal(data['names'],names)
    N,D=int(data['train_end']),int(data['dev_end'])
    assert N==1196 and D-N==42 and len(data['idx'])-D==195
    assert not set(data['ids'][:N])&set(data['ids'][N:])
    assert np.array_equal(np.float32([r['mix'] for r in cfg['rules'].values()]),mix)
    assert np.array_equal(data['source_rows'][:N],np.load(P/'all.npz')['keep'])
    assert np.array_equal(audit[:,1],data['ids'])
    tr=np.flatnonzero(keep[:N]);dev=N+np.flatnonzero(keep[N:D])
    k=np.load(CACHE/'fixed_labels.npz');rows=k['rows'];new=k['y']
    selected=~np.isin(rows,[5,11])
    rows,new=rows[selected],new[selected]
    for i,channel in [(6,1),(17,1),(0,3)]:new[rows==i,:,44+channel]=0
    count=len(rows)
    aug=[q['i'] for q in json.loads((HERE/'augment/qc.json').read_text()) if q['safe']]
    assert len(aug)==len(set(aug))==21 and set(aug)<=set(rows)
    extra_y=[]
    for i in aug:
        pair=np.load(CACHE/'aug'/f'{i}.npz')['y']
        ref=new[list(rows).index(i)]
        assert np.allclose(pair[0],ref[:,:44],atol=.0002),i
        extra_y.append(np.c_[pair[2],ref[:,44:]])
    rows=np.r_[rows,aug]
    new=np.concatenate([new,np.array(extra_y,'f')])
    base=labels(data)
    y=torch.from_numpy(np.concatenate([base[tr],new,base[dev]])).cuda()
    N=len(tr)+len(rows);D=N+len(dev)
    print(N,D-N,flush=True)
    assert (decode(y[...,:K+2],torch.tensor(mix,device='cuda'))-target(y[:,:,:40])).abs().max()<.0001
    x=read(data['idx'][np.r_[tr,tr[:len(rows)],dev]])
    for n,i in enumerate(rows):
        x[len(tr)+n].copy_(torch.from_numpy(np.load(CACHE/(f'kfeat{i}.npy' if n<count else f'aug/strong{i}.npy'))).view_as(x[0]))
    b=16
    steps=2500
    torch.manual_seed(1303)
    model=Model().cuda()
    # Existing population normalization from the original V4 training split.
    stats=torch.load(J/'probe/k6_space_grid_203.pt',map_location='cpu',weights_only=True)
    model.mean.copy_(stats['mu']);model.inv.copy_(stats['inv'])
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
    def step():
        opt.zero_grad(set_to_none=True)
        mask=(torch.rand((b,30),device='cuda')<.12).repeat_interleave(2,dim=1)
        losses=objective(model,buf,y[index],mask)
        torch.dot(losses,coeff).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        stat.add_(losses.detach())
    rng=np.random.default_rng(1303)
    order=np.concatenate([rng.permutation(N) for _ in range(steps*b//N+1)])[:steps*b].reshape(steps,b)
    best=float('inf')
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
                scores=quality(decode(pred,ema.mix),y[N:D,:,:40]).tolist()
            r=dict(step=i+1,loss=(stat@coeff).item()/125,pieces=(stat/125).tolist(),
                   dev=scores,seconds=time.time()-t)
            assert np.isfinite(scores+[r['loss']]).all()
            print(i+1,round(r['loss'],5),[round(a,4) for a in scores],round(r['seconds'],1),flush=True)
            stat.zero_()
            err=(pred[:,:,34:]-y[N:D,:,40:44]).abs()
            active=y[N:D,:,40:44].abs()>=.35
            r['waist_mae']=err.mean((0,1)).tolist()
            r['active_mae']=float(err[active].mean())
            r['combined']=scores[-1]+.05*r['active_mae']+.2*float(err.mean())
            if r['combined']<best:
                torch.save(ema.state_dict(),OUT/'next.pt')
                (OUT/'next.pt').replace(OUT/'best.pt')
                best=r['combined']
            log.append(r)
            (OUT/'history.json').write_text(json.dumps(log,indent=2))
    print('done',best,torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
