"""Self-supervised 3-D teacher and two 2-D students. No rotations, axes or hand labels."""
from motion import *
import argparse,copy
def run(a):
    torch.manual_seed(2412)
    torch.set_float32_matmul_precision('high')
    t=time.time()
    pose=a.task!='teacher'
    bank=loadbank('train')
    val=loadbank('dev')
    js=sample(val,256)
    valdirs=directions(js)
    fixed0=project(js)
    fixed1=project(js,True)
    mask=hide3(valdirs)
    mixed=a.mix
    if mixed:
        mocap=torch.tensor(np.load(P/'emokine.npz')['train3d'],device=D)
        print('3d clips',len(mocap))
    if pose:teacher=frozen(a.teacher+'.pt')
    model=(Encoder(36) if pose else Teacher()).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=list(model.parameters());dest=list(ema.parameters())
    lr=torch.tensor(.0001,device=D)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.025,betas=(.9,.97),fused=True,capturable=True)
    total=torch.zeros((),device=D)
    def step():
        opt.zero_grad(set_to_none=True)
        n=8 if mixed else 0
        j=sample(bank,64-n)
        if mixed:j=torch.cat([j,mocap[torch.randint(len(mocap),(n,),device=D)]])
        a1=(torch.rand(64,1,1,device=D)-.5)
        angle=a1*torch.where(torch.rand_like(a1)<.45,math.tau,1.3)
        j=rotate(j,angle)
        d=directions(j)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if not pose:
                m=hide3(d)
                z=model.tokens(d,m)
                pred=model.decode(z)
                loss=loss3(pred,d)+.6*((pred-d).square().mean(-1)*m).mean()
            else:
                inp=project(j,a.task=='robust')
                q=teacher.tokens(d)
                z=model(inp)
                pred=teacher.decode(z)
                loss=alignment(z,q)+2*loss3(pred,d)
        loss.backward()
        nn.utils.clip_grad_norm_(src,1.)
        opt.step()
        total.add_(loss.detach())
    @torch.no_grad()
    def check():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if pose:
                y=teacher.decode(ema(fixed0))
                h=teacher.decode(ema(fixed1))
            else:
                y=ema.decode(ema.tokens(valdirs))
                h=ema.decode(ema.tokens(valdirs,mask))
            return judge(y,valdirs).tolist(),judge(h,valdirs).tolist()
    log=[]; best=1e6
    print(a.name,sum(p.numel() for p in src),'started',round(time.time()-t,1),flush=True)
    for i in range(a.steps):
        lr.fill_(.0008*min((i+1)/150,1)*(.05+.95*math.cos(math.pi*i/a.steps/2)**2))
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%250==0 or i+1==a.steps:
            clean,corrupt=check()
            v=clean[0]+corrupt[0]
            assert math.isfinite(v)
            loss=total.item()/(i+1-(log[-1]['step'] if log else 0));total.zero_()
            if v<best:
                torch.save(ema.state_dict(),HERE/(a.name+'.pt'))
                best=v
            row=dict(step=i+1,loss=loss,clean=clean,corrupt=corrupt,seconds=time.time()-t)
            log.append(row)
            (HERE/(a.name+'.json')).write_text(json.dumps(dict(args=vars(a),log=log),indent=2))
            print(a.name,i+1,round(loss,5),round(clean[0],3),round(corrupt[0],3),round(row['seconds'],1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['teacher','clean','robust'])
    p.add_argument('--teacher',default='teacher')
    p.add_argument('--name')
    p.add_argument('--mix',action='store_true')
    p.add_argument('--steps',type=int,default=5000)
    a=p.parse_args()
    a.name=a.name or a.task
    with torch.cuda.stream(torch.cuda.Stream()):run(a)
