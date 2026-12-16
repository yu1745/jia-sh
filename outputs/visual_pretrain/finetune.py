from pretrain import *
from train_motion import targets,local,load,infer,jobs
def dataset():
    j,u=[torch.tensor(np.stack(t),device='cuda',dtype=torch.float32) for t in zip(*(targets(c) for c in jobs))]
    x=torch.from_numpy(np.load(P/'v0.npy',mmap_mode='c')).to('cuda')
    alt=torch.from_numpy(np.load(P/'v1.npy',mmap_mode='c')[16:48]).to('cuda')
    return (x,local(j),u.reshape(-1,25,4,17,2).mean(2)),alt
def fine(data,alt,teacher,seed,method,steps=1200):
    name=method+str(seed)
    torch.manual_seed(seed)
    x,j,u=data
    target=teacher.encode(j.reshape(len(x),25,-1))
    m=Motion(False).cuda()
    if method!='scratch':
        ck=torch.load(H/(name+'_ssl.pt'),weights_only=True,map_location='cpu')
        keys=('stem.',) if method=='masked' else ('stem.','visual.')
        wanted={k:v for k,v in ck.items() if k.startswith(keys)}
        assert set(wanted)=={k for k in m.state_dict() if k.startswith(keys)}
        m.load_state_dict(wanted,strict=False)
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True,capturable=True)
    def step():
        idx=torch.randint(48,len(x),(8,),device='cuda')
        a=x[idx].float()/127.5-1.
        a=a*(.8+.4*torch.rand(8,1,1,1,1,device='cuda'))+.2*torch.rand(8,1,1,1,1,device='cuda')-.1
        pred,z,hm=m(a,teacher)
        gt=u[idx].reshape(-1,17,1,2)
        w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
        heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
        delta=pred-j[idx]
        loss=8*delta.abs().mean()+10*delta.diff(dim=1).abs().mean()+2*(z-target[idx]).abs().mean()+.19*heat
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    torch.cuda.synchronize();start=time.perf_counter();best=float('inf');log=[]
    for i in range(13,steps+1):
        g.replay()
        if i%200==0 or i==50:
            p,z,_=infer(m,x[:16],teacher)
            e=(p-j[:16]).norm(dim=-1).mean().item()*1000
            log.append([i,loss.item(),e,time.perf_counter()-start])
            if e<best:
                best=e;torch.save(dict(state=m.state_dict(),step=i,seed=seed,lift=False),H/(name+'.pt'))
    ck=torch.load(H/(name+'.pt'),weights_only=True);m.load_state_dict(ck['state'])
    with open(H/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow('step loss val_joint_mm seconds'.split());w.writerows(log)
    evaluate(name,m,x[16:48],alt,j[16:48],teacher,ck['step'])
def evaluate(name,m,first,alt,j,teacher,step):
    a,z,_=infer(m,first,teacher)
    b,z2,_=infer(m,alt,teacher)
    print(name,step,round(float((a-j).norm(dim=-1).mean()*1000),2),round(float((b-j).norm(dim=-1).mean()*1000),2),flush=True)
    np.savez_compressed(H/(name+'.npz'),pred=a.cpu().numpy(),tokens=z.cpu().numpy(),gt=j.cpu().numpy(),alt=b.cpu().numpy(),alt_tokens=z2.cpu().numpy())
if __name__=='__main__':
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        data,alt=dataset()
        teacher=load('joint','cuda').requires_grad_(False)
        for seed in [551,907,177]:
            for method in ['plain','warm']:
                name=method+str(seed)
                ck=torch.load(H.parent/'portrait_gpu'/(name+'.pt'),weights_only=True,map_location='cuda')
                m=Motion(False).cuda();m.load_state_dict(ck['state'])
                evaluate(name,m,data[0][16:48],alt,data[1][16:48],teacher,ck['step'])
            for method in ['masked','contrast','joint','scratch']:
                fine(data,alt,teacher,seed,method)
