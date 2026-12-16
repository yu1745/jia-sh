"""Paired-motion RGB student ensemble, one matched action head and original six-axis mapping."""
from compare import blend, verify_detail, B, ev
from probe import Probe, objective, actions
from train_rgb import load_rgb
from motion import HERE, W, P
from pathlib import Path
import numpy as np, torch, json, math, copy, hashlib

O=HERE/'six_compare'
O.mkdir(exist_ok=True)
names=[f'fold{fold}_pca_rgb_sensor_{seed}' for fold in range(3) for seed in [125,515,918]]
@torch.no_grad()
def embed(nets,a):
    x=torch.tensor(a,device='cuda')
    return torch.stack([torch.cat([net(batch) for batch in x.split(64)]) for net in nets]).mean(0)

def fit(v,y):
    torch.manual_seed(772)
    model=Probe(48).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=list(model.parameters());dest=list(ema.parameters())
    lr=torch.tensor(.0001,device='cuda')
    opt=torch.optim.AdamW(src,lr=lr,weight_decay=.03,betas=(.9,.97),fused=True,capturable=True)
    wt=torch.zeros(13,device='cuda')
    def step():
        opt.zero_grad(set_to_none=True)
        i=torch.randint(1764,(32,),device='cuda')
        loss=objective(model(v[i]),y[i],wt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(src,1.)
        opt.step()
    steps=2400
    log=[]; best=math.inf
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
            with torch.no_grad():dev=objective(ema(v[1764:1806]),y[1764:1806],wt).item()
            assert np.isfinite(dev)
            if dev<best:
                torch.save(ema.state_dict(),O/'head.pt')
                best=dev
            log.append(dict(step=i+1,dev=dev))
    (O/'history.json').write_text(json.dumps(log,indent=2))
    print('best',min(log,key=lambda x:x['dev']),flush=True)
def main():
    nets=[load_rgb(k) for k in names]
    v=embed(nets,np.load(P/'rgb_pca.npy'))
    labels=np.load(W/'semantic_proto/labels.npz')['labels']
    assert len(v)==len(labels)==2001
    if not (O/'head.pt').exists():
        fit(v,torch.tensor(labels[:1806,:,:15],device='cuda'))
    head=Probe(48).cuda().eval().requires_grad_(False)
    head.load_state_dict(torch.load(O/'head.pt',weights_only=True))
    with torch.inference_mode():
        pred=actions(torch.cat([head(z) for z in v[1806:].split(48)])).cpu().numpy()
        metrics=ev.measures(pred,labels[1806:])
        frozen=ev.measures(np.load(B/'prediction.npz')['q'],labels[1806:])
        print('heldout',frozen['mae'],metrics['mae'],flush=True)
        info=dict(checkpoints=names,head_sha256=hashlib.sha256((O/'head.pt').read_bytes()).hexdigest(),
                  baseline=frozen,paired=metrics,clips={})
        for name in ['first','second','occlusion','wide']:
            data=np.load(P/f'pca_hold_{name}.npz')
            ref=np.load(B/f'real/{name}.npz')
            starts=data['starts'];a=ref['axes'];n=len(a)
            assert np.array_equal(starts,ref['starts']) and starts[-1]+240==n
            z=embed(nets,data['rgb'])
            out=verify_detail(blend(head(z).cpu().numpy(),n,starts),name)
            b=out['axes']
            assert a.shape==b.shape==(n,6)
            np.savez(O/(name+'.npz'),**out,starts=starts)
            columns=['frame','seconds']+[f'{m}_{k}' for m in ['frozen','paired'] for k in ['x','y','z','roll','pitch','yaw']]
            np.savetxt(O/(name+'.csv'),np.c_[np.arange(n),np.arange(n)/30,a,b],delimiter=',',fmt='%.6f',header=','.join(columns),comments='')
            info['clips'][name]=dict(n=n,windows=len(starts),difference=ev.mae(b,a).mean(0).tolist())
            print(name,n,'ranges',b.min(0).round(2),b.max(0).round(2),flush=True)
        (O/'results.json').write_text(json.dumps(info,indent=2,allow_nan=False))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
