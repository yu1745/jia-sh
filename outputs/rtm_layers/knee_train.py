"""Run from the project root after knee_data and knee_cache. The test split is scored separately."""
from knee_data import A,B,P,jobs,cuts,json,sys,time,np
from knee_model import make,torch,nn,ortho
from recover_train import C,R,objective,rot6,SEEDS
from train import F
def load():
    sub=cuts()
    entries=json.loads((A/'windows.json').read_text())
    assert len(entries)==len(jobs)
    meta=[dict(r,bottom=192) for r in entries]+sub
    assert all(r['bottom']==192 or (not r['low'] and r['bottom']>=r['max_knee']+5.99) for r in meta)
    assert [r['i'] for r in sub]==json.loads((B/'strict_ids.json').read_text())
    x=torch.from_numpy(np.concatenate([np.load(C/'full.npy'),np.load(B/'strict.npy')])).cuda()
    gt=np.load(P/'truth.npy')
    t=torch.from_numpy(gt[[r['i'] for r in meta]]).cuda()
    ids={role:torch.tensor([i for i,r in enumerate(meta) if r['role']==role],device='cuda') for role in ['train','dev','test']}
    assert len(x)==len(t) and torch.isfinite(x).all()
    return x,t,meta,ids

def loss(m,p,t):
    if m!='O':return objective(p,t,None,'H')
    d=(p[:,:,:2]-t[:,:,:2])*5
    e=p[:,:,2:]-rot6(t[:,:,3:12].unflatten(-1,(3,3)))
    return 2*e.abs().mean()+.45*e.diff(dim=1).abs().mean()+.65*d.abs().mean()+.32*d.diff(dim=1).abs().mean()

def predict(net,x,idx):
    net.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        out=torch.cat([net(x[j]) for j in idx.split(64)]).float()
    return out

def stats(m,p,t):
    l=float(loss(m,p,t))
    if m=='O':
        r=ortho(p[:,:,2:]).flatten(2)
        err=torch.rad2deg(torch.acos((((t[:,:,3:12]*r).sum(2)-1)/2).clamp(-1,1)))
        return [l,float(err.mean()),float(abs(p[:,:,:2]-t[:,:,:2]).mean()*1000)]
    diff=(p-t[:,:,2])*1000
    return [l,float(abs(diff).mean()),float(abs(diff[:,4:]-diff[:,:-4]).mean())]

def restore(m,seed,folder=A):
    net=make(m)
    net.load_state_dict(torch.load(folder/f'{m}{seed}.pt',map_location='cpu',weights_only=True))
    return net.cuda().eval()

def train(m,s,bank,steps=1600):
    x,t,meta,ids=bank
    torch.manual_seed(s)
    net=make(m).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.025,fused=True)
    order=np.random.default_rng(s).integers(len(ids['train']),size=(steps,32))
    batches=ids['train'][torch.from_numpy(order).cuda()]
    pref=f'{m}{s}';hist=[];best=np.inf
    torch.manual_seed(s+5000)
    start=time.time();total=0
    for step,ind in enumerate(batches.unbind(),1):
        net.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x[ind])
        l=loss(m,p,t[ind]);l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.param_groups[0]['lr']=.00005+.00115*.5*(1+np.cos(np.pi*step/steps))*min(step/50,1.)
        opt.step()
        total=total+l.detach()
        if step%200==0 or step==steps:
            pred=predict(net,x,ids['dev'])
            val,main,aux=stats(m,pred,t[ids['dev']])
            assert np.isfinite(val)
            tr=total.item()/(step-(hist[-1]['step'] if hist else 0))
            hist.append(dict(step=step,train=tr,val=val,main=main,aux=aux))
            print(pref,step,np.round([tr,val,main,aux],4),round(time.time()-start,1),flush=True)
            total=0
            if val<best:
                best=val;chosen=step
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    if steps<200:return
    torch.save(state,A/f'{pref}.pt')
    (A/f'{pref}.json').write_text(json.dumps(dict(mode=m,seed=s,best=best,step=chosen,history=hist,params=sum(v.numel() for v in net.parameters()))))
if __name__=='__main__':
    if not (B/'strict.npy').exists():raise RuntimeError('Run knee_cache.py first')
    bank=load()
    modes=sys.argv[1] if len(sys.argv)>1 else 'HMAVO'
    for s in SEEDS:
        for m in modes:
            if not (A/f'{m}{s}.json').exists():train(m,s,bank)
