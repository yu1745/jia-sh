from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'body_pretrain'))
from train import dataset,Motion,load,infer,jobs,torch,np,csv,time
import propagate as ev
def axes(j):
    a,b,c,d=(j[:,:,i] for i in (5,6,11,12))
    return torch.stack((b-a,d-c,(a+b-c-d)*.5),2)
def labels(clips):
    j,p,r=map(ev.tensor,zip(*(ev.inputs(c) for c in clips)))
    return ev.center(j),ev.ros(p),r
@torch.no_grad()
def score(x,ref):
    c,p,r=ref
    m=ev.metrics(*ev.runhead(net,x,c),p,r).mean(0)
    return [*m[:4].tolist(),m[4:7].mean().item(),m[7:10].mean().item(),m[10].item()]
def fit(data,teacher,seed,lift,steps=1600,warm=False):
    name=mode+str(seed)
    torch.manual_seed(seed)
    x,j,u=data
    target=teacher.encode(j.reshape(len(x),25,-1))
    m=Motion(lift).cuda()
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    if warm:
        pre=torch.optim.AdamW(list(m.stem.parameters())+list(m.heat.parameters()),lr=.001,fused=True,capturable=True)
        def pretrain():
            idx=torch.randint(48,len(x),(8,),device='cuda')
            a=x[idx].float()/127.5-1.
            a=a*(.8+.4*torch.rand(8,1,1,1,1,device='cuda'))+.2*torch.rand(8,1,1,1,1,device='cuda')-.1
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=m.heat(m.stem(a.flatten(0,1).permute(0,3,1,2))).flatten(2).float()
            gt=u[idx].reshape(-1,17,1,2)
            w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
            loss=-(w*logits.log_softmax(-1)).sum(-1).mean()
            pre.zero_grad(set_to_none=True);loss.backward();pre.step()
            return loss.detach()
        for _ in range(12):preloss=pretrain()
        pg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(pg,stream=torch.cuda.current_stream()):preloss=pretrain()
        for i in range(13,401):pg.replay()
        print('2d warmup',seed,preloss.item(),flush=True)
        torch.save(dict(stem=m.stem.state_dict(),heat=m.heat.state_dict()),H/f'warmup{seed}.pt')
        del pg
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
        if mode!='control':
            d=axes(delta)
            loss=loss+7*d.abs().mean()+6*d[:,:,2].abs().mean()+4*d.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    torch.cuda.synchronize();start=time.perf_counter();best=best6=float('inf');log=[]
    for i in range(13,steps+1):
        g.replay()
        if i%200==0 or i==50:
            p,z,_=infer(m,x[:16],teacher)
            e=(p-j[:16]).norm(dim=-1).mean().item()*1000
            scores=score(p,valid)
            crit=scores[0]/20+scores[5]/.2
            row=[i,loss.item(),e,time.perf_counter()-start,*scores,crit]
            print(name,np.round(row,4),flush=True);log.append(row)
            if e<best:
                best=e;torch.save(dict(state=m.state_dict(),step=i,seed=seed,lift=lift),H/(name+'.pt'))
            if crit<best6:
                best6=crit;torch.save(dict(state=m.state_dict(),step=i,seed=seed,lift=lift),H/(name+'six.pt'))
    for suffix in ['','six']:
        ck=torch.load(H/(name+suffix+'.pt'),weights_only=True);m.load_state_dict(ck['state'])
        p,z,_=infer(m,x[16:48],teacher)
        q,_,_=infer(m,alt,teacher)
        np.savez_compressed(H/(name+suffix+'.npz'),pred=p.cpu().numpy(),alt=q.cpu().numpy(),gt=j[16:48].cpu().numpy())
    with open(H/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow('step loss val_joint_mm seconds rot roll pitch yaw mm norm return_mae score'.split());w.writerows(log)
if __name__=='__main__':
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        net=ev.load_net('gap_transformer').requires_grad_(False)
        valid=labels(jobs[:16])
        teacher=load('joint','cuda').requires_grad_(False)
        data,alt=dataset()
        for mode in sys.argv[1:] or ['axis','control']:
            for seed in [551,907,177]:
                fit(data,teacher,seed,False,1200,True)

