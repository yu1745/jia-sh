"""Resume the orientation branch with back-only targets and a frozen reference for context frames."""
from rear_data import *
from torch.nn import functional as F
import time,os,gc
def direction(r):
    return F.normalize(r[...,::2,2],dim=-1,eps=.03)
def objective(p,t,back,teacher,mode):
    r=ortho(p)
    err=r-t
    chord=(err.square().sum((-1,-2))+.0001).sqrt()
    aux=abs(p-t[:,:,:,:2].transpose(-1,-2).flatten(2)).mean(2)
    face=(direction(r)-direction(t)).square().sum(-1)
    vel=err.diff(dim=1).abs().mean((-1,-2))
    def mean(v,b):return (v*b).sum()/b.sum().clamp_min(1)
    l=mean(chord+.4*aux,back)+.24*mean(vel,back[:,1:]&back[:,:-1])
    if mode=='yaw':l=l+.38*mean((face+.0025).sqrt()+.4*face,back)
    # No non-back ground-truth regression. Preserve the previous network on context tokens.
    return l+.8*mean((r-teacher).square().sum((-1,-2)).add(.0001).sqrt(),~back)
@torch.no_grad()
def score(net,dev):
    x,t,w=dev
    p=ortho(predict(net,x,torch.arange(len(x),device='cuda')))
    net.train()
    angle=torch.rad2deg(torch.acos((((p*t).sum((-1,-2))-1)/2).clamp(-1,1)))
    def yaw(q):return torch.rad2deg(torch.atan2(q[:,:,0,2],q[:,:,2,2]))
    e=abs((yaw(p)-yaw(t)+180)%360-180)
    a,y,b=[float((q*w).sum()) for q in (angle,e,(e>90).float()*100)]
    return dict(angle=a,yaw=y,bad=b,score=a+.5*y+.25*b)
def fit(mode,s,bank,dev,cap=48000):
    prefix=mode+str(s)
    if (L/f'{prefix}.json').exists():return
    x,t,back,ref=bank
    model=previous('hard',s).train()
    torch.manual_seed(s+520)
    optlr=torch.tensor(.00002,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=optlr,weight_decay=.025,fused=True,capturable=True)
    order=torch.from_numpy(np.random.default_rng(s).integers(len(x),size=(cap,32))).cuda()
    ind=order[0].clone();total=torch.zeros((),device='cuda')
    def one():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x[ind])
        loss=objective(p,t[ind],back[ind],ref[ind],mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        total.add_(loss.detach())
    initial=score(model,dev)
    best=anchor=initial['score'];chosen=last=decays=0
    peak=.00020
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    hist=[dict(step=0,train=None,lr=0,**initial)]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    start=time.time();reason='cap'
    with torch.cuda.stream(stream):
        for k in range(4):ind.copy_(order[k]);one()
        with torch.cuda.graph(graph,stream=stream):one()
        for k in range(4,cap):
            if k<=100:optlr.fill_(peak*max(.1,k/100))
            ind.copy_(order[k]);graph.replay();step=k+1
            if step%500:continue
            val=score(model,dev)
            avg=total.item()/500;total.zero_()
            assert np.isfinite(avg) and np.isfinite(val['score'])
            hist.append(dict(step=step,train=avg,lr=peak,**val))
            if val['score']<best:
                best=val['score'];chosen=step
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                torch.save(state,L/f'{prefix}.tmp');os.replace(L/f'{prefix}.tmp',L/f'{prefix}.pt')
            if best<anchor*.997:anchor=best;last=step
            if step%2000==0 or step==500:
                print(prefix,step,round(avg,5),np.round(list(val.values()),3),chosen,round(time.time()-start,1),flush=True)
            (L/f'{prefix}.log').write_text(json.dumps(hist))
            if step-last>=4000:
                if decays>=2 and step>=16000:reason='plateau';break
                if decays<2:
                    decays+=1;peak*=.35;optlr.fill_(peak);last=step;anchor=best
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))['step'].item())==step
    torch.save(state,L/f'{prefix}.pt')
    (L/f'{prefix}.json').write_text(json.dumps(dict(mode=mode,seed=s,best=best,chosen=chosen,stop=step,reason=reason,history=hist)))
    print('done',prefix,step,chosen,best,reason,flush=True)
def main():
    x,t,b,g,ids,v=data('train')
    dx,dt,db,dg,dids,dv=data('dev')
    assert set(ids).isdisjoint(dids)
    dev=(dx,dt[:,:,3:].unflatten(-1,(3,3)),weights(db,dg))
    for s in [941,203,517]:
        ref=ortho(predict(previous('hard',s),x,torch.arange(len(x),device='cuda')))
        for mode in ('yaw','rot'):
            fit(mode,s,(x,t[:,:,3:].unflatten(-1,(3,3)),b,ref),dev)
            gc.collect()
if __name__=='__main__':main()
