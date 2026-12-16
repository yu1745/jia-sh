"""Resume the Q orientation head only, train until sustained validation plateau."""
from large_train import assemble,prior,read_weights,SEEDS,angleloss,rot_error,predict,torch,np,nn,P,H,json,sys,os,gc,time
from hard_cache import B,L,block
from collections import Counter

def support(plan):
    flags=[];data=np.load(B/'labels.npy')
    for i,c in enumerate(plan):
        rig=np.memmap(P.parent/f"sixh/motion/{c['id']}.bin",'f','r',offset=c['start']*204,shape=(100,17,3))[::4]
        a=rig[:,15:17,1];k=rig[:,13:15,1]
        flags.append((data[i,:,13]>0)&(a.max(1)<.20)&(k.min(1)>.25)&(a.min(1)>-.06))
    np.save(B/'grounded.npy',np.stack(flags))
def harddata(roles):
    plan=json.loads((L/'plan.json').read_text())
    truth=np.load(B/'labels.npy')
    if not (B/'grounded.npy').exists():support(plan)
    ground=np.load(B/'grounded.npy')
    xs=[];keep=[];counts=[]
    for i in range(0,len(plan),block):
        with np.load(B/f'f{i}.npz') as f:
            idx=f['ids'];mask=np.array([plan[j]['role'] in roles for j in idx])
            if mask.any():
                xs.append(f['x'][mask]);keep.extend(idx[mask]);counts.extend(f['counts'][mask])
    info={}
    for role in sorted(roles):
        sub=[i for i in keep if plan[i]['role']==role];u=truth[sub]
        side=(abs(abs(np.rad2deg(np.arctan2(u[:,:,5],u[:,:,11])))-90)<=30)
        bend=(u[:,:,12]>=30)&(u[:,:,12]<=110);sq=ground[sub]
        info[role]=dict(windows=len(sub),motions=len(set((plan[i]['id'],plan[i]['start']) for i in sub)),
                        dances=len(set(plan[i]['id'] for i in sub)),kinds=dict(Counter(plan[i]['kind'] for i in sub)),
                        bend=int(bend.sum()),side=int(side.sum()),combo=int((side&bend).sum()),grounded=int(sq.sum()),
                        squat_views=int((sq.sum(1)>=4).sum()),squat_motions=len({(plan[i]['id'],plan[i]['start']) for i,yes in zip(sub,sq.sum(1)>=4) if yes}),
                        detector_rate=float(np.mean([d/25 for i,d in zip(keep,counts) if plan[i]['role']==role])))
        print(role,info[role],flush=True)
        (L/f'data_{role}.json').write_text(json.dumps(info[role],indent=2))
    return np.concatenate(xs),truth[keep],[plan[i] for i in keep],ground[keep]
def build():
    x,t,ids,_=assemble()
    dev=(x[ids['dev']],t[ids['dev']])
    # Store only training features in half precision; validation uses the unrounded cache.
    cpu=x.cpu().numpy()
    origin=ids['train'].cpu().numpy()
    y=t[ids['train']].cpu().numpy()
    del x,t;torch.cuda.empty_cache()
    q,truth,meta,g=harddata(['train','dev'])
    valid=np.array([c['role']=='dev' for c in meta]);train=~valid
    n=len(origin);nh=int(train.sum())
    db=torch.empty((n+nh,25,1170),device='cuda',dtype=torch.float16)
    for k in range(0,n,512):db[k:min(n,k+512)].copy_(torch.from_numpy(cpu[origin[k:k+512]]))
    del cpu
    db[n:].copy_(torch.from_numpy(q[train]))
    ty=torch.from_numpy(np.concatenate([y,truth[train,:,:13]])).cuda()
    harddev=(torch.from_numpy(q[valid]).cuda(),torch.from_numpy(truth[valid,:,:13]).cuda())
    for a in db.split(512):assert torch.isfinite(a).all()
    return db,ty,n,[dev,harddev]

@torch.no_grad()
def score(net,devs):
    out=[]
    for x,t in devs:
        p=predict(net,x,torch.arange(len(x),device='cuda'))
        out.extend([float(angleloss(p,t)),float(rot_error(p,t))])
    net.train()
    return dict(loss=.5*(out[0]+out[2]),old_loss=out[0],old_angle=out[1],hard_loss=out[2],hard_angle=out[3])
def train(bank,s,control=False,cap=80000):
    m='base' if control else 'hard'
    name=f'{m}{s}'
    if (L/f'{name}.json').exists():return
    x,t,n,devs=bank
    net=read_weights('Qlong',s);net.train()
    rng=np.random.default_rng(s+1200)
    order=rng.integers(n,size=(cap,32))
    if not control:order[:,:12]=rng.integers(n,len(x),size=(cap,12))
    order=torch.from_numpy(order).cuda()
    lr=torch.tensor(.00003,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.025,fused=True,capturable=True)
    total=torch.zeros((),device='cuda');ind=order[0].clone()
    def one():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x[ind].float())
        loss=angleloss(p,t[ind]);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        total.add_(loss.detach())
    torch.manual_seed(s+3500)
    initial=score(net,devs);best=anchor=initial['loss']
    print(name,'initial',initial,flush=True)
    hist=[dict(step=0,train=None,lr=0,**initial)]
    chosen=last=decays=0
    peak=.0003
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    start=time.time()
    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    reason='cap'
    with torch.cuda.stream(stream):
        for k in range(4):
            ind.copy_(order[k]);one()
        with torch.cuda.graph(graph,stream=stream):one()
        for k in range(4,cap):
            if k<=120:lr.fill_(peak*max(.1,k/120))
            ind.copy_(order[k]);graph.replay();step=k+1
            if step%500:continue
            val=score(net,devs)
            avg=total.item()/500;total.zero_()
            assert np.isfinite(avg) and np.isfinite(val['loss'])
            hist.append(dict(step=step,train=avg,lr=peak,**val))
            if val['loss']<best:
                best=val['loss'];chosen=step
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                torch.save(state,L/f'{name}.tmp');os.replace(L/f'{name}.tmp',L/f'{name}.pt')
            if best<anchor*.997:
                anchor=best;last=step
            if step%2000==0 or step==500:
                print(name,step,round(avg,5),np.round([val['loss'],val['old_angle'],val['hard_angle'],best],5),chosen,round(time.time()-start,1),flush=True)
            (L/f'{name}.log').write_text(json.dumps(hist))
            if step-last>=4000:
                if decays>=2 and step>=16000:
                    reason='plateau';break
                if decays<2:
                    decays+=1;peak*=.35;lr.fill_(peak);last=step;anchor=best
                    print(name,'reduce',step,peak,flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))['step'].item())==step
    torch.save(state,L/f'{name}.pt')
    (L/f'{name}.json').write_text(json.dumps(dict(seed=s,control=control,step=chosen,stop=step,reason=reason,best=best,history=hist)))
    print('done',name,step,chosen,best,reason,flush=True)
if __name__=='__main__':
    if 'labels' in sys.argv:support(json.loads((L/'plan.json').read_text()))
    else:
        bank=build()
        for s in (941,203,517):
            train(bank,s)
            gc.collect()
        if 'control' in sys.argv:
            for s in (941,203,517):
                train(bank,s,True)
                gc.collect()
