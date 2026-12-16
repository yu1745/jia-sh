"""Capture the same fixed-size training step to avoid CPU dispatch overhead."""
from knee_train import *
import gc
def fit(m,s,bank,steps=1600):
    x,t,meta,ids=bank
    torch.manual_seed(s)
    net=make(m).cuda()
    order=np.random.default_rng(s).integers(len(ids['train']),size=(steps,32))
    batches=ids['train'][torch.from_numpy(order).cuda()]
    sched=torch.as_tensor([.00005+.00115*.5*(1+np.cos(np.pi*step/steps))*min(step/50,1.) for step in range(1,steps+1)],dtype=torch.float32,device='cuda')
    lr=sched[0].clone()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.025,fused=True,capturable=True)
    pref=f'{m}{s}';hist=[];best=np.inf
    torch.manual_seed(s+5000)
    start=time.time()
    ind=batches[0].clone();total=torch.zeros((),device='cuda')
    def one():
        opt.zero_grad(set_to_none=True)
        xx,tt=x[ind],t[ind]
        if m in 'RSTWFB':
            # Reverse only the order of the already extracted tokens, keeping the frozen E context.
            # Rebase its three displacement channels and the ground truth at the new origin.
            def reverse(a):
                b=a[16:].flip(1)
                return torch.cat([a[:16],torch.cat((b[:,:,:3]-b[:,:1,:3],b[:,:,3:]),2)])
            xx,tt=reverse(xx),reverse(tt)
        if m=='T':
            vis=xx[:,:,218:]
            xx=torch.cat([xx[:,:,:218],vis*F.dropout(torch.ones_like(vis[:,:1]),p=.25)],2)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(xx)
        l=loss(m,p,tt)
        if m in 'SWFB':
            delta=p[:,4:]-p[:,:-4]
            true=tt[:,4:,2]-tt[:,:-4,2]
            l=l+2.5*((true.abs()<.02)*F.relu((delta-true).abs()-.01)).mean()
            if m=='W':
                l=l+2.5*((true.abs()>=.08)*(delta-true).abs()).mean()
            if m=='F':
                l=l+4*((true.abs()>=.08)*F.relu(.06-delta*true.sign())).mean()
            if m=='B':
                # Supervise longer-baseline motion from all anchors and penalize shrinkage.
                e=p-tt[:,:,2]
                l=l+1.25*(e.unsqueeze(1)-e.unsqueeze(2)).abs().mean()
                l=l+2*((true.abs()>=.08)*F.relu(.8*true.abs()-delta*true.sign())).mean()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        total.add_(l.detach())
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for k in range(4):
            ind.copy_(batches[k]);lr.copy_(sched[k]);one()
        with torch.cuda.graph(graph,stream=stream):one()
        for k in range(4,steps):
            ind.copy_(batches[k]);lr.copy_(sched[k]);graph.replay()
            step=k+1
            if step%200==0 or step==steps:
                pred=predict(net,x,ids['dev']);net.train()
                val,main,aux=stats(m,pred,t[ids['dev']])
                assert np.isfinite(val)
                tr=total.item()/(step-(hist[-1]['step'] if hist else 0))
                hist.append(dict(step=step,train=tr,val=val,main=main,aux=aux))
                print(pref,step,np.round([tr,val,main,aux],4),round(time.time()-start,1),flush=True)
                total.zero_()
                if val<best:
                    best=val;chosen=step
                    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))['step'].item())==steps
    if steps<1600:return
    torch.save(state,A/f'{pref}.pt')
    (A/f'{pref}.json').write_text(json.dumps(dict(mode=m,seed=s,best=best,step=chosen,history=hist,params=sum(v.numel() for v in net.parameters()))))
if __name__=='__main__':
    bank=load()
    modes=sys.argv[1] if len(sys.argv)>1 else 'OVAMH'
    for s in (941,517,203):
        for m in modes:
            if not (A/f'{m}{s}.json').exists():
                fit(m,s,bank,3200 if m in 'LRSTWFB' else 1600)
                gc.collect()
