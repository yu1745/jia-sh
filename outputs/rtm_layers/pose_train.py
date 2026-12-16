"""Controlled readout benchmark. Same full-body splits, optimizer, loss and seeds for all frozen encoders."""
from pose_bank import MODELS,H,L,P,B,jobs,np,time,torch,F,sys,json,os
from knee_model import Context,nn,ortho
from large_model import depthloss,angleloss,rot_error
from knee_train import SEEDS,loss as prior_loss
import gc
class Compare(nn.Module):
    def __init__(self,visual):
        super().__init__()
        self.visual=visual
        self.pose=nn.Sequential(nn.Linear(209,128),nn.GELU(),nn.Linear(128,96))
        self.motion=nn.Sequential(nn.Linear(209,96),nn.GELU(),nn.Linear(96,96))
        self.layers=Context('A').layers
        self.out=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,128),nn.GELU(),nn.Linear(128,9))
        if visual:
            self.proj=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,16),nn.GELU())
            self.mix=nn.Sequential(nn.Linear(16*(12+17),128),nn.GELU(),nn.Dropout(.16),nn.Linear(128,96))
            yy,xx=torch.meshgrid(torch.arange(8),torch.arange(6),indexing='ij')
            self.register_buffer('centres',torch.stack([xx+.5,yy-.5],-1).float().reshape(1,1,1,48,2))
    def forward(self,x,v):
        p=x[:,:,:209]
        a=self.pose(p)+self.motion(((p-p.mean(1,keepdim=True))*4).clamp(-5,5))
        if self.visual:
            feat=self.proj(v.float())
            spatial=feat.unflatten(2,(4,2,3,2)).mean((3,5))
            delta=x[:,:,209:].unflatten(-1,(17,2)).unsqueeze(-2)*6-self.centres
            local=torch.softmax(delta.square().sum(-1)*(-.5/.72**2),dim=-1)@feat
            a=a+self.mix(torch.cat([spatial.flatten(2),local.flatten(2)],2))
        for layer in self.layers:
            if isinstance(layer,nn.Sequential):a=a+layer(a.transpose(1,2)).transpose(1,2)
            else:a=layer(a)
        y=self.out(a).float()
        return torch.cat([.2*(y[:,:,:3]-y[:,:1,:3]),y[:,:,3:]],-1)
def trainloss(p,t):
    e=p[:,:,:2]-t[:,:,:2]
    return angleloss(p[:,:,3:],t)+.60*depthloss(p[:,:,2],t)+1.5*e.abs().mean()+.75*e.diff(dim=1).abs().mean()
def metrics(p,t):
    q=angleloss(p[:,:,3:],t);d=prior_loss('S',p[:,:,2],t)
    a=rot_error(p[:,:,3:],t)
    dx,dy,dz=abs(p[:,:,:3]-t[:,:,:3]).mean((0,1))*1000
    return dict(angle_loss=q.item(),depth_loss=d.item(),angle=a.item(),mm=dz.item(),x=dx.item(),y=dy.item())
def load(m):
    x=torch.from_numpy(np.load(B/f'{m}_inputs.npy')).cuda()
    g=torch.from_numpy(np.load(B/f'{m}_grid.npy')).cuda()
    t=torch.from_numpy(np.load(P/'truth.npy')[:,:,:12]).cuda()
    ids={role:torch.tensor([i for i,c in enumerate(jobs) if c['role']==role],device='cuda') for role in ['train','dev','test']}
    assert [len(ids[k]) for k in ['train','dev','test']]==[2171,234,231]
    return x,g,t,ids
@torch.no_grad()
def pred(net,x,g,idx):
    net.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=torch.cat([net(x[j],g[j] if net.visual else None) for j in idx.split(48)])
    net.train();return p
def run(m,bank,s,visual,steps=2400):
    x,g,t,ids=bank
    key=m+('_visual' if visual else '_key')+str(s)
    if (L/f'{key}.json').exists():return
    torch.manual_seed(s)
    net=Compare(visual).cuda()
    order=np.random.default_rng(s).integers(len(ids['train']),size=(steps,32))
    batches=ids['train'][torch.from_numpy(order).cuda()]
    sched=torch.as_tensor([.00005+.00115*.5*(1+np.cos(np.pi*k/steps))*min(k/50,1.) for k in range(1,steps+1)],dtype=torch.float32,device='cuda')
    lr=sched[0].clone()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.025,fused=True,capturable=True)
    total=torch.zeros((),device='cuda')
    ind=batches[0].clone()
    def one():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x[ind],g[ind] if visual else None)
        l=trainloss(p,t[ind]);l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();total.add_(l.detach())
    torch.manual_seed(s+5000)
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    hist=[];start=time.time();best=float('inf')
    with torch.cuda.stream(stream):
        for k in range(4):ind.copy_(batches[k]);lr.copy_(sched[k]);one()
        with torch.cuda.graph(graph,stream=stream):one()
        for k in range(4,steps):
            ind.copy_(batches[k]);lr.copy_(sched[k]);graph.replay();step=k+1
            if step%200:continue
            val=metrics(pred(net,x,g,ids['dev']),t[ids['dev']])
            score=val['angle_loss']+.6*val['depth_loss']
            assert np.isfinite(score)
            hist.append(dict(step=step,score=score,train=total.item()/200,**val))
            total.zero_()
            if score<best:
                best=score;chosen=step
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))['step'].item())==steps
    net.load_state_dict(state)
    torch.save(state,L/f'{key}.pt')
    np.save(L/f'{key}.npy',pred(net,x,g,ids['test']).cpu().numpy())
    (L/f'{key}.json').write_text(json.dumps(dict(model=m,visual=visual,seed=s,best=best,step=chosen,history=hist)))
    print(key,chosen,round(best,4),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for m in sys.argv[1:] or MODELS:
        if not (B/f'{m}_inputs.npy').exists():continue
        bank=load(m)
        for s in SEEDS:
            for visual in (True,False):
                run(m,bank,s,visual)
                gc.collect()
        del bank;torch.cuda.empty_cache()
