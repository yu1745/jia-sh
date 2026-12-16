"""Visible-arm diagnostic, output is in screen space only. Never change the frozen control stream."""
from compare import *
def data(pca):
    suffix='_pca' if pca else ''
    x=torch.tensor(np.load(P/f'rgb{suffix}.npy'),device=D)
    r=torch.tensor(np.load(P/f'paired_rgb{suffix}.npz')['rgb'],device=D)
    t=np.load(P/'arm_targets.npz')
    return x,r,*[torch.tensor(t[k],device=D).float() for k in ('y','real','w','gt','mask')]
def train(tag,kind,seed,d):
    x,r,y,t,w,_,_=d
    torch.manual_seed(seed)
    net=Probe(1312).cuda()
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    src=list(net.parameters());dest=list(ema.parameters())
    lr=torch.tensor(.0001,device=D)
    opt=torch.optim.AdamW(src,lr=lr,weight_decay=.03,betas=(.9,.97),fused=True,capturable=True)
    total=torch.zeros((),device=D)
    weight=torch.tensor([.6]*4+[2.]*4+[.65]*4+[2.]*2,device=D)
    if kind=='synth':
        rx=x[:1764];rt=y[:1764];rw=torch.ones_like(rt)
    else:
        rx=r[:42];rt=t[:42];rw=w[:42]
    if kind=='wrong':
        rt=rt.roll(68,1);rw=rw.roll(68,1)
    def loss(a,b,mask):
        e=a-b
        return (e.square()*weight*(1+4*b.abs())*mask).mean()+.25*(change(e)*mask).abs().mean()
    def step():
        opt.zero_grad(set_to_none=True)
        i=torch.randint(1764,(32,),device=D)
        ix=torch.randint(len(rx),(8,),device=D)
        z=net(torch.cat([x[i],rx[ix]]))[...,:14]
        target=torch.cat([y[i],rt[ix]])
        mask=torch.cat([torch.ones_like(y[i]),rw[ix]])
        l=loss(z,target,mask)
        l.backward()
        nn.utils.clip_grad_norm_(src,1.)
        opt.step()
        total.add_(l.detach())
    log=[];best=1e6
    steps=2400
    for i in range(steps):
        lr.fill_(.0006*min((i+1)/100,1)*(.05+.95*math.cos(math.pi*i/steps/2)**2))
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%200==0:
            with torch.no_grad():
                dev=loss(ema(x[1764:1806])[...,:14],y[1764:1806],1.).item()
            l=total.item()/200;total.zero_()
            assert np.isfinite([l,dev]).all()
            if dev<best:
                torch.save(ema.state_dict(),HERE/(tag+'.pt'));best=dev
            log.append(dict(step=i+1,loss=l,dev=dev))
    (HERE/(tag+'.json')).write_text(json.dumps(log,indent=2))
    print(tag,round(best,5),flush=True)
def summary(a,b,valid):
    out=[]
    for i in (-2,-1):
        m=valid[:,:,i]>0
        pred=a[:,:,i][m];gt=b[:,:,i][m]
        hit=(abs(gt)>=.35)&(abs(pred)>=.35)&(gt*pred>0)
        out.append(dict(mae=float(abs(pred-gt).mean()),corr=float(torch.corrcoef(torch.stack([gt,pred]))[0,1]),
                 f1=float(2*hit.sum()/((abs(gt)>=.35).sum()+(abs(pred)>=.35).sum())),
                 false_quiet=float((abs(pred[abs(gt)<.1])>=.35).float().mean())))
    return out
@torch.inference_mode()
def evaluate(prefix,pca,kind,d,seeds):
    x,r,y,t,w,g,ok=d
    nets=[loadprobe(prefix+'_'+str(seed),1312) for seed in seeds]
    def run(x):
        return torch.stack([net(x)[:,:,:14] for net in nets]).mean(0)
    pred=torch.cat([run(z) for z in x[1806:].split(64)])
    m=summary(pred,y[1806:],torch.ones_like(pred))
    real=summary(run(r[49:]),g[49:],ok[49:])
    folder=P/prefix
    folder.mkdir(exist_ok=True)
    for k in ['first','second','occlusion','wide']:
        v=np.load(P/('pca_'*int(pca)+f'hold_{k}.npz'))
        n=len(np.load(B/f'real/{k}.npz')['axes'])
        raw=run(torch.tensor(v['rgb'],device=D)).cpu().numpy()
        a=blend(np.pad(raw,((0,0),(0,0),(0,1))),n,v['starts'])
        strength=np.zeros((n,13))
        strength[:,11:]=a[:,12:14].clip(-1,1)
        np.savez(folder/f'{k}.npz',strength=strength,arm=a[:,:14])
    results=diagnostic(folder)
    for group,entries in results.items():
        results[group]={k:v for k,v in entries.items() if k.startswith('arm_')}
    b=results['lateral']['arm_side']
    print(prefix,'side,stable,FP',b['hit'][0],b['stable_hit'][0],b['false_alarm'][0],results['all']['arm_up'],'syn',np.round([z['f1'] for z in m],3),'real',np.round([z['f1'] for z in real],3),flush=True)
    return dict(synthetic=m,real=real,audit=results,seeds=seeds)
def run():
    seeds=[125,515,918]
    out={}
    for pca in [False,True]:
        d=data(pca)
        for kind in ['synth','paired','wrong']:
            prefix='arms_'+('pca_' if pca else '')+kind
            for seed in seeds:
                tag=prefix+'_'+str(seed)
                if 'eval' not in sys.argv:
                    with torch.cuda.stream(torch.cuda.Stream()):train(tag,kind,seed,d)
            if 'train' not in sys.argv:
                out[prefix]=evaluate(prefix,pca,kind,d,seeds)
                (HERE/'arm_test.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':run()
