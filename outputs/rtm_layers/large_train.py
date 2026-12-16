"""Train only after every VMD block is ready. Reuse the identical dev/test frame indices."""
from large_plan import L,D,P,H,jobs,np,time,json,sys
from knee_train import A,SEEDS,load as prior,predict,loss as prior_loss
from large_model import net,reverse,torch,rot_error,angleloss,depthloss,nn
import gc,os
DEPTH=('same','cont','mix')
MODES=DEPTH+('O','Q','R','J')
def assemble():
    plan=json.loads((L/'plan.json').read_text())
    truth=np.load(D/'truth.npy')
    x0,t0,meta,ids=prior()
    n0=len(x0)
    active=ids['train'];nt=len(active)
    assert set(r['id'] for r in plan).isdisjoint(r['id'] for r in meta if r['role']!='train')
    unique={(c['id'],c['start']) for c in jobs if c['role']=='train'}
    for r in plan:
        key=(r['id'],r['start']);assert key not in unique
        unique.add(key)
    assert len(unique)==20000
    total=n0+len(plan)+sum(not r['low'] for r in plan)
    x=torch.empty((total,25,1170),device='cuda')
    t=torch.empty((total,25,13),device='cuda')
    x[:n0]=x0;t[:n0]=t0
    del x0,t0
    b=n0;det=[];cropids=[];heights=[]
    for i in range(0,len(plan),200):
        with np.load(D/f'b{i}.npz') as f:
            a=f['x'];c=f['crop'];idx=f['idx']
            assert len(a)==min(200,len(plan)-i) and len(c)==len(idx)
            assert all(i<=j<i+len(a) and not plan[j]['low'] and h-plan[j]['knee']>=5.99 for j,h in zip(idx,f['height']))
            q=b+len(a);end=q+len(c)
            x[b:q].copy_(torch.from_numpy(a));x[q:end].copy_(torch.from_numpy(c))
            t[b:q].copy_(torch.from_numpy(truth[i:i+len(a)]));t[q:end].copy_(torch.from_numpy(truth[idx]))
            det.extend(f['det'].tolist());cropids.extend(idx.tolist());heights.extend(f['height'].tolist())
            b=end
    ids['train']=torch.cat([active,torch.arange(n0,b,device='cuda')])
    assert len(set(cropids))==len(cropids) and len(det)==len(plan)
    assert torch.isfinite(t[:b,:,:12]).all()
    for a in x[:b].split(256):assert torch.isfinite(a).all()
    report=dict(unique=len(unique),vmds=len(set(k for k,s in unique)),full=len(plan)+sum(c['role']=='train' for c in jobs),
                new=len(plan),new_crops=len(cropids),all_crops=len(ids['train'])-len(plan)-sum(c['role']=='train' for c in jobs),
                training=len(ids['train']),detected=np.mean(det)/25,missed=sum(d==0 for d in det),
                val=len(ids['dev']),test=len(ids['test']),min_margin=min(float(h)-plan[i]['knee'] for h,i in zip(heights,cropids)))
    print(report,flush=True)
    (L/'dataset.json').write_text(json.dumps(report,indent=2))
    return x[:b],t[:b],ids,nt

def read_weights(m,s):
    model=net(m)
    model.load_state_dict(torch.load(L/f'{m}{s}.pt',map_location='cpu',weights_only=True))
    return model.cuda().eval()
def fit(m,s,bank):
    x,t,ids,nt=bank
    steps={'same':3200,'cont':12800,'mix':12800,'Qlong':6400,'Qhard':6400}.get(m,4800)
    pre=m in ('cont','mix','Qlong','Qhard')
    torch.manual_seed(s)
    model=net(m)
    if m in ('Qlong','Qhard'):
        model.load_state_dict(torch.load(L/f'Q{s}.pt',map_location='cpu',weights_only=True))
    elif pre:model.load_state_dict(torch.load(A/f'S{s}.pt',map_location='cpu',weights_only=True))
    model.cuda()
    rng=np.random.default_rng(s)
    order=rng.integers(len(ids['train']),size=(steps,32))
    if m=='mix':
        # Retain more of the older synthetic side and forward-bend views.
        order[:,::4]=rng.integers(nt,size=(steps,8))
    if m=='Qhard':
        labels=t[ids['train']]
        yaw=torch.rad2deg(torch.atan2(labels[:,:,5],labels[:,:,11])).abs()
        bend=(labels[:,:,12]>=30)&(labels[:,:,12]<=110)
        for col,mask in enumerate([bend,(yaw>=60)&(yaw<=120),yaw>=135]):
            subset=torch.where(mask.sum(1)>=4)[0].cpu().numpy()
            order[:,col*4:col*4+4]=rng.choice(subset,size=(steps,4))
    batch=ids['train'][torch.from_numpy(order).cuda()]
    maxlr=.00048 if pre else .0012
    sched=torch.as_tensor([.00005+(maxlr-.00005)*.5*(1+np.cos(np.pi*k/steps))*min(k/50,1.) for k in range(1,steps+1)],dtype=torch.float32,device='cuda')
    lr=sched[0].clone()
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.025,fused=True,capturable=True)
    pref=f'{m}{s}';hist=[];best=np.inf
    torch.manual_seed(s+5000)
    start=time.time()
    ind=batch[0].clone();total=torch.zeros((),device='cuda')
    def one():
        opt.zero_grad(set_to_none=True)
        xx,tt=x[ind],t[ind]
        if m in DEPTH:xx,tt=reverse(xx),reverse(tt)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(xx)
        if m in DEPTH:l=depthloss(p,tt)
        elif m=='O':l=prior_loss(m,p,tt)
        else:l=angleloss(p,tt)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        total.add_(l.detach())
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for k in range(4):
            ind.copy_(batch[k]);lr.copy_(sched[k]);one()
        with torch.cuda.graph(graph,stream=stream):one()
        for k in range(4,steps):
            ind.copy_(batch[k]);lr.copy_(sched[k]);graph.replay()
            step=k+1
            if step%200==0:
                pred=predict(model,x,ids['dev']);model.train()
                target=t[ids['dev']]
                if m in DEPTH:
                    val=prior_loss('S',pred,target).item()
                    main=abs(pred-target[:,:,2]).mean().item()*1000
                else:
                    val=main=rot_error(pred[:,:,-6:],target).item()
                assert np.isfinite(val)
                tr=total.item()/200;total.zero_()
                hist.append(dict(step=step,train=tr,val=val,main=main))
                if val<best:
                    best=val;chosen=step
                    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                if step%1600==0 or step==200:
                    print(pref,step,np.round([tr,val,main,best],5),round(time.time()-start,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))['step'].item())==steps
    torch.save(state,L/f'{pref}.pt')
    (L/f'{pref}.json').write_text(json.dumps(dict(mode=m,seed=s,best=best,step=chosen,history=hist,params=sum(v.numel() for v in model.parameters()))))
if __name__=='__main__':
    bank=assemble()
    for s in (517,203,941):
        for m in (sys.argv[1:] or MODES):
            if not (L/f'{m}{s}.json').exists():
                fit(m,s,bank)
                gc.collect()
