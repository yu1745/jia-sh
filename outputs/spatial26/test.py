from train import *
torch.set_num_threads(3)
torch.manual_seed(551)
m=TokenVideo().cuda()
teacher=load('joint','cuda').requires_grad_(False)
print(sum(p.numel() for p in m.parameters()))
ck=torch.load(H.parent/'torso/warmup551.pt',weights_only=True,map_location='cpu')
m.stem.load_state_dict(ck['stem']);m.heat.load_state_dict(ck['heat'])
m.visual.to(memory_format=torch.channels_last);m.stem.to(memory_format=torch.channels_last)
r=Reader()
_,(rgb,(j,c,u))=next(r.batches(0,1));r.pool.shutdown()
x=rgb.cuda().float()/127.5-1
j,c=j.cuda(),c.cuda()
def run():
    m.zero_grad(set_to_none=True)
    a,v,h=m(x)
    pose,path=unpack(a,v,teacher)
    loss=(pose-j).abs().mean()+(path-c).abs().mean()
    loss.backward()
    return loss.detach(),a.detach(),v.detach(),h.detach()
with torch.cuda.stream(torch.cuda.Stream()):
    torch.cuda.synchronize()
    for _ in range(3):out=run()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):out=run()
    for _ in range(3):g.replay()
    torch.cuda.synchronize()
    print('loss and outputs',out[0].item(),[tuple(t.shape) for t in out[1:]],'GiB',torch.cuda.max_memory_reserved()/2**30)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert out[2][:,0,:3].abs().max()==0
    for part in [m.visual,m.joint,m.st,m.blocks,m.head]:
        print('grad',next(part.parameters()).grad.norm().item())
    with torch.no_grad():print('eval',m.eval()(x)[0].shape)
