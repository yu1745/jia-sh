"""One pass over 4096 new solo dances, with a matched legacy replay control.

Train in four resumable stages of 256 updates each. The two arms share an F
initialization, paired replay, weighting, seed, optimizer and update count.
Compare only on development splits. Do not select or replace a deployed model.
"""
from action_cache_paths import action_cache
from scale_eval import GridRoll,pred,at,evaluate,read as paired,cache,seeds,torch,np
from scale_fit import order
from dance_batch_dataset import DanceDataset
from dance_batch_plan import ROOT,OUT,CACHE,atomic,read,digest
import argparse,sys,time,json
SAVE=OUT/'grid_trial'
TAGS=('old','dance')
STEPS=256

def chunk(k):
    ds=DanceDataset('train',available_only=True)
    by_i={j['i']:j for j in ds.rows}
    ds.rows=[by_i[j] for j in range((k-1)*1024,k*1024)]
    x,y,v,_=ds.preload()
    return x,y.cuda(),v.cuda()

def load_old():
    base=[cache/f'base{i}.npz' for i in range(112)]+[cache/f'p{i}.npz' for i in order]
    x,y,v,b,_=paired(base)
    assert len(x)==2240 and not set(b)&{'02','04'}
    train=action_cache('primitives')
    prior,yy,vv,b,_=paired([train/f'train{i}.npz' for i in range(192)])
    assert not set(b)&{'02','04'}
    valid=(yy[::2].abs().amax(1)>.0004).repeat_interleave(2)
    return (x,y,v),(prior[valid.cpu()],yy[valid],vv[valid])

def checkpoint(tag,seed,k):
    return SAVE/f'{tag}_{seed}_{k}.pt' if k else at('F',seed)

def run(k,tag,seed,base,extra,hashcode):
    name=checkpoint(tag,seed,k)
    if name.exists():
        assert torch.load(name,weights_only=True,map_location='cpu')['hash']==hashcode
        return
    m=GridRoll().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.00012,weight_decay=.03,fused=True)
    prev=torch.load(checkpoint(tag,seed,k-1),weights_only=True,map_location='cpu')
    if k>1:
        assert prev['hash']==hashcode
        m.load_state_dict(prev['model'])
        opt.load_state_dict(prev['optimizer'])
    else:m.load_state_dict(prev)
    # Reset dropout identically in both arms. CPU shuffles do not consume GPU RNG.
    torch.manual_seed(500000+seed+1000*k)
    rng=np.random.default_rng(85577+seed+k*231)
    x,y,v=base
    xx,yy,vv=extra
    common=(2*rng.integers(len(x)//2,size=(STEPS,3,1))+np.arange(2)).reshape(STEPS,6)
    if tag=='dance':ind=rng.permutation(len(xx)).reshape(STEPS,4)
    else:ind=rng.integers(len(xx),size=(STEPS,4))
    ids=torch.from_numpy(common);ii=torch.from_numpy(ind)
    gid=ids.cuda();gii=ii.cuda()
    host=torch.empty((10,*x.shape[1:]),dtype=x.dtype,pin_memory=True)
    losses=[];t0=time.monotonic()
    m.train()
    for j in range(STEPS):
        torch.index_select(x,0,ids[j],out=host[:6])
        torch.index_select(xx,0,ii[j],out=host[6:])
        target=torch.cat((y[gid[j]],yy[gii[j]]))
        view=torch.cat((v[gid[j]],vv[gii[j]]))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=m(host.cuda())
        err=p-target
        loss=(err.square()*(1+target.abs())*(1+view.deg2rad().sin().square())).mean()
        # Last 4 examples are independent in both arms. Never compare unrelated clips as a pair.
        loss+=.35*(err[:6:2]-err[1:6:2]).square().mean()
        loss+=.25*(err[:,6:]-err[:,:-6]).square().mean()+.2*p.diff(dim=1).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(torch.stack([loss.detach(),err.detach().abs().mean()*25]))
    hist=torch.stack(losses).view(-1,32,2).mean(1).cpu().tolist()
    tmp=name.with_suffix('.partial')
    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),hash=hashcode,history=hist),tmp)
    tmp.replace(name)
    print(tag,seed,k*STEPS,round(time.monotonic()-t0,1),'sec',round(hist[-1][0],5),flush=True)

def diagnose(k,probe):
    # A probe is always confined to the same prefix of dev; never touch test.
    dev=DanceDataset('dev',available_only=probe)
    if probe:
        assert len(dev)>=48
        dev.rows=dev.rows[:48]
    x,y,v,c=dev.preload()
    old,oy,ov,_,oc=paired([cache/f'base{i}.npz' for i in range(112,128)])
    inputs={'dance_dev':(x,y,v,c.numpy()),'legacy_dev':(old,oy.cpu(),ov.cpu(),oc)}
    table={}
    for group,(grid,y,yaw,crop) in inputs.items():
        labels=y.numpy()*25;view=yaw.numpy()
        snap={};errors={}
        for tag in ('F','old','dance'):
            pred_list=[]
            for seed in seeds:
                model=GridRoll()
                state=torch.load(at('F',seed) if tag=='F' else checkpoint(tag,seed,k),weights_only=True,map_location='cpu')
                model.load_state_dict(state if tag=='F' else state['model'])
                model.cuda()
                p=torch.cat([pred(model,z.cuda()).cpu() for z in grid.split(16)]).numpy()*25
                pred_list.append(p)
                del model,state
            mean=np.mean(pred_list,axis=0)
            metrics=evaluate(mean,labels,view,np.broadcast_to(crop[:,None],labels.shape),'legacy')
            metrics['seed_mae']=np.abs(np.stack(pred_list)-labels).mean(axis=(1,2)).tolist()
            metrics['windows']=len(labels)
            snap[tag]=metrics
            errors[tag]=np.abs(mean-labels).mean(axis=1)
        d=errors['old']-errors['dance']
        boot=np.random.default_rng(15231).choice(d,(5000,len(d))).mean(1)
        snap['paired_delta_deg']=[float(d.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]
        table[group]=snap
        print(group,[(tag,snap[tag]['mae']) for tag in ('F','old','dance')],flush=True)
    atomic(SAVE/(('probe' if probe else 'dev')+f'_{k}.json'),table)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--through',type=int,choices=(1,2,3,4),default=4)
    args.add_argument('--probe',action='store_true')
    args.add_argument('--evaluate',action='store_true')
    a=args.parse_args()
    torch.set_num_threads(3)
    SAVE.mkdir(parents=True,exist_ok=True)
    hashcode=digest([read(OUT/'plan.json'),read(OUT/'encoder.json'),'trial-v1'])
    base=prior=None
    for stage in range(1,a.through+1):
        if all(checkpoint(g,s,stage).exists() for g in TAGS for s in seeds):continue
        if base is None:base,prior=load_old()
        group=chunk(stage)
        for s in seeds:
            for tag in TAGS:
                run(stage,tag,s,base,group if tag=='dance' else prior,hashcode)
        del group
    del base,prior
    if a.probe or a.evaluate:diagnose(a.through,a.probe)
