"""Specialize the C pretraining weights on actions with a separate heading MLP."""
from model import *
from experiment import features,MEAN,STD,truth,physical,lab,D,L,n,N,P,home,REAL,HEADING,PAIRED
from fit import order
import math,copy,json,time,hashlib
SAVE=WEIGHTS.parent
def init():
    ck=torch.load(home('C')/'pre.pt',weights_only=True,map_location='cpu')
    model=ActionFirst()
    sd={k:v for k,v in ck.items() if k in model.state_dict()}
    sd['center']=torch.tensor(MEAN)
    sd['scale']=torch.tensor(STD)
    for k in ('weight','bias'):
        v=ck['actions.2.'+k]
        x=v.reshape(4,38,*v.shape[1:])
        sd['actions.2.'+k]=x[:,:32].reshape(128,*v.shape[1:]).clone()
        sd['heading.2.'+k]=x[:,36:].reshape(8,*v.shape[1:]).clone()
        sd['heading.0.'+k]=ck['actions.0.'+k].clone()
    model.load_state_dict(sd,strict=True)
    return model.cuda()

def evaluate(q,h,y,t):
    ok=abs(y)>=.35
    fire=abs(q)>=.35
    prec=(ok&fire&(q*y>0)).sum((0,1))
    f1=2*prec/(ok.sum((0,1))+fire.sum((0,1))).clamp_min(1)
    macro=f1[ok.any((0,1))].mean().item()
    yaw=lambda a:torch.rad2deg(torch.atan2(a[:,:,0],a[:,:,1]))
    angle=float(((yaw(h)-yaw(t)+180)%360-180).abs().mean())
    return dict(macro=macro,mae=float((q-y).abs().mean()),heading=angle,hip=float(f1[13]),chest=float(f1[7]))

def train():
    idx=np.r_[0:D,L:n]
    x=features('C',idx)
    assert len(x)==1769
    y=torch.from_numpy(truth[idx,:,:32]).cuda()
    h=torch.from_numpy(physical[idx,:,5:]).cuda()
    w=torch.from_numpy(np.load(P/'targets.npz')['quality'][idx]).cuda()
    torch.manual_seed(1303)
    model=init()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=[p.detach() for p in model.parameters()]
    dest=list(ema.parameters())
    v=(y-model.center)/model.scale
    weight=w*(1+3*y.abs())
    print('parameters',sum(p.numel() for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=torch.tensor(.00001,device='cuda'),weight_decay=.025,fused=True,capturable=True)
    ix=torch.empty(16,dtype=torch.long,device='cuda')
    slots=[torch.empty_like(x[:16],pin_memory=True) for _ in range(3)]
    ev=[torch.cuda.Event() for _ in slots]
    inp=torch.empty_like(x[:16],device='cuda')
    stat=torch.zeros(2,device='cuda')
    torch.manual_seed(1733)
    def step():
        opt.zero_grad(set_to_none=True)
        mask=(torch.rand((16,30),device='cuda')<.12).repeat_interleave(2,dim=1)
        q,r=model(inp,mask,standardized=True)
        action=((q-v[ix]).square()*weight[ix]).mean()
        heading=(r-h[ix]).square().mean()
        loss=action+.15*heading
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        stat.add_(torch.stack([action,heading]).detach())
    history=[];best=-1;start=time.time()
    for i,ids in enumerate(order(True,1500)):
        s=i%3
        xs=torch.from_numpy(ids);ix.copy_(xs)
        ev[s].synchronize();torch.index_select(x,0,xs,out=slots[s])
        inp.copy_(slots[s],non_blocking=True);ev[s].record()
        opt.param_groups[0]['lr'].fill_(.00018*min((i+1)/100,1)*(.06+.94*math.cos(math.pi*i/3000)**2))
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%125==0:
            with torch.no_grad():
                q,r=[torch.cat(items) for items in zip(*[ema(a.cuda()) for a in x[N:D].split(16)])]
                metrics=evaluate(q,r,y[N:D],h[N:D])
            row=dict(step=i+1,loss=(stat/125).tolist(),**metrics,sec=time.time()-start)
            print(row,flush=True)
            history.append(row);stat.zero_()
            (OUT/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
            if metrics['macro']>best:
                best=metrics['macro']
                torch.save(ema.state_dict(),SAVE/'action_best.pt')
            if i==1499:torch.save(ema.state_dict(),SAVE/'action_final.pt')
    bundle=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    bundle.update(format='c40-actions',head=torch.load(SAVE/'action_best.pt',map_location='cpu',weights_only=True))
    tmp=SAVE/'v6.partial'
    torch.save(bundle,tmp);tmp.replace(SAVE/'v6.pt')
    (HERE/'selection.json').write_text(json.dumps(dict(selected=max(history,key=lambda r:r['macro']),
        final=history[-1],sha256=hashlib.sha256((SAVE/'v6.pt').read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):train()
