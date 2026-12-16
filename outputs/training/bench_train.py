"""Single-GPU cached-feature trainer with equivalent eager / CUDA Graph paths."""
from multiview import *
import json,sys
def loss_step(net,bank,B):
    ix=torch.randint(len(bank[0]),(B,),device=DEVICE)
    x,s,gt,r,d,v=[a[ix] for a in bank]
    off=(torch.rand(B,1,1,2,device=DEVICE)-.5)*.032
    x=x+off+torch.randn_like(x)*.00032;gt=gt+off
    y,h,l,aux=net(x,s+torch.randn_like(s)*.02,v.float())
    t=(gt-h.unsqueeze(2))/l.unsqueeze(2)
    center=t[:,:,11:13].mean(2)
    dr=y[:,:,:6]-r;dc=y[:,:,6:8]-center*10
    e=(.48+y[:,:,8:9]*.1)/l-d
    de=e-e.mean(1,keepdim=True)
    return dr.abs().mean()*2+.36*dc.abs().mean()+.36*e.abs().mean()+.39*de.abs().mean()+.15*e.diff(dim=1).abs().mean()+.20*(y[:,:,9:]-t.flatten(2)).abs().mean()+.4*dr.diff(dim=1).abs().mean()+.25*(aux-r).abs().mean()
def run(bank,B,graph,steps=300):
    torch.manual_seed(427)
    net=Multi().to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.02,fused=True,capturable=True)
    def step():
        opt.zero_grad(set_to_none=True)
        loss=loss_step(net,bank,B)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return loss.detach()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(10):loss=step()
    if graph:
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
        g.replay()
    else:loss=step()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for i in range(steps):
        if graph:g.replay()
        else:loss=step()
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    assert torch.isfinite(loss)
    stats=dict(batch=B,graph=graph,steps=steps,steps_sec=steps/elapsed,windows_sec=B*steps/elapsed,peak_MB=torch.cuda.max_memory_allocated()/1e6,loss=loss.item())
    print(stats,flush=True)
    return stats,[p.detach().cpu() for p in net.parameters()]
if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    bank=dataset();bank[-1]=bank[-1].half()
    results=[]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for B in [16,64]:
            a,p=run(bank,B,False)
            results.append(a)
            try:
                b,q=run(bank,B,True)
                b['rms_param_diff']=np.mean([(m-n).square().mean().item() for m,n in zip(p,q)])**.5
                results.append(b)
            except RuntimeError as err:raise
    (HERE/'train_bench.json').write_text(json.dumps(results,indent=2))


