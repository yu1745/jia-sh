"""Train independent Grid5 heads, with dev-only checkpoint selection."""
from grid5_model import *
from grid5_pairs import COUNTS,path
from grid5_data import labels,ACTORS,NAMES
from dance_batch_dataset import DanceDataset
from scale_fit import cache,order
import argparse,io,time

def read_split(split,legacy=True):
    ds=DanceDataset(split)
    n=len(ds);m=COUNTS[split]*2
    if legacy:
        replay=([cache/f'base{i}.npz' for i in range(112)]+[cache/f'p{i}.npz' for i in order]
                if split=='train' else [cache/f'base{i}.npz' for i in range(112,128)])
    else:replay=[]
    N=n+m+2*len(replay)
    X=torch.empty((N,30,84,768),dtype=torch.float16)
    y=np.zeros((N,240,6),'f')
    crops=np.zeros(N,bool)
    y[:n]=labels(split)
    group=['dance']*n
    for i in range(n):
        d=ds[i]
        X[i].copy_(d['x'])
        crops[i]=d['crop']
    print(split,n,'originals in RAM',flush=True)
    for i,f in enumerate(replay):
        ix=slice(n+m+i*2,n+m+i*2+2)
        with np.load(f) as a:
            assert not set(a['body'])&{'02','04'}
            X[ix].copy_(torch.from_numpy(a['x']))
            y[ix,:,2]=25*a['y']
            y[ix,:,1]=a['yaw']
            crops[ix]=a['crop']
    seen=set()
    for i in range(COUNTS[split]):
        ix=slice(n+i*2,n+i*2+2)
        file=path(split,i)
        with np.load(io.BytesIO(file.read_bytes())) as a:
            desc=read(SAVE/'scores'/split/(file.stem+'.json'))
            assert desc['split']==split and digest(desc)==str(a['signature'])
            assert str(a['body']) in ACTORS[split] and int(a['source']) not in seen
            seen.add(int(a['source']))
            X[ix].copy_(torch.from_numpy(a['x']))
            y[ix]=a['y']
            crops[ix]=bool(a['crop'])
            group.extend([str(a['family'])]*2)
    print(split,'total',len(X),'paired study rows',m,'roll replay',len(X)-n-m,flush=True)
    return X,torch.from_numpy(y).permute(0,2,1).contiguous(),n,m,crops,np.array(group)

def schedule(seed,steps,n,m,N):
    r=np.random.default_rng(seed+970041)
    assert n==4096 and m>0 and N>n+m
    def pairs(k,offset,b):
        return (offset+2*r.integers(k//2,size=(steps,b,1))+np.arange(2)).reshape(steps,2*b)
    base=np.concatenate([r.permutation(n) for _ in range((steps*8+n-1)//n)])[:steps*8].reshape(steps,8)
    return torch.from_numpy(np.c_[base,pairs(m,n,2),pairs(N-n-m,n+m,1),r.integers(n,size=(steps,4))].astype('int64'))

def dev_error(k,net,dev):
    x,y,n,m,*_=dev
    p=physical(k,raw(net,x if k=='roll' else x[:n+m]))
    col=0 if k=='base_pitch' else NAMES.index(k)
    t=y[:len(p),col]
    e=diff(k,p,t).abs()
    b=e[:n].mean()
    s=e[n:n+m].mean()
    score=.7*b+.3*s
    if k.endswith('pitch'):
        score=.35*b+.35*s+.3*e[t.abs()>=7].mean()
    elif k=='squat':
        score=.45*b+.25*s+.3*e[t>.45].mean()
    elif k=='roll':
        score=.55*b+.20*s+.25*e[n+m:].mean()
    return torch.stack([b,s,score]).cpu().tolist()

def fit(seed,train,dev,steps,graph=True):
    signature=meta()
    done=SAVE/f'train_{seed}.json'
    if done.exists():
        a=read(done)
        assert a['signature']==signature and a['steps']==steps
        return
    X,Y,n,m,*_=train
    ids=schedule(seed,steps,n,m,len(X))
    heads={k:model(k,seed,old=k=='roll').cuda() for k in TASKS}
    params=[dict(params=net.parameters(),lr=.000065 if k=='roll' else .00045) for k,net in heads.items()]
    opt=torch.optim.AdamW(params,weight_decay=.03,fused=True,capturable=graph)
    torch.manual_seed(seed+5664)
    host=torch.empty((18,*X.shape[1:]),dtype=X.dtype,pin_memory=True)
    gpu=torch.empty_like(host,device='cuda')
    y=torch.empty((18,6,240),device='cuda')
    stats=torch.zeros((len(TASKS),2),device='cuda')
    best=dict.fromkeys(TASKS,1e9);logs=[]
    def step():
        opt.zero_grad(set_to_none=True)
        losses=[];norms=[]
        for key,net in heads.items():
            if key=='base_pitch':
                xx=torch.cat([gpu[:8],gpu[14:]])
                yy=torch.cat([y[:8],y[14:]])
            else:
                size=14 if key=='roll' else 12
                xx=gpu[:size];yy=y[:size]
            with torch.autocast('cuda',dtype=torch.bfloat16):p=net(xx)
            v=loss(key,p,yy)
            v.backward()
            losses.append(v.detach())
            norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
        stats[:,0].add_(torch.stack(losses))
        stats[:,1].add_(torch.stack(norms))
        opt.step()
    history=SAVE/f'curve_{seed}.json'
    start=time.monotonic()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cg=None
    with torch.cuda.stream(stream):
        for j in range(steps):
            torch.index_select(X,0,ids[j],out=host)
            gpu.copy_(host)
            y.copy_(Y[ids[j]])
            if j<4 or not graph:step()
            else:
                if cg is None:
                    cg=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg,stream=stream):step()
                cg.replay()
            if (j+1)%256==0 or j+1==steps:
                data=stats.cpu().numpy()/(j+1-(logs[-1]['step'] if logs else 0))
                assert np.isfinite(data).all()
                stats.zero_()
                record=dict(step=j+1,heads={})
                for i,(k,net) in enumerate(heads.items()):
                    b,s,score=dev_error(k,net,dev)
                    assert np.isfinite(score)
                    record['heads'][k]=dict(loss=float(data[i,0]),grad=float(data[i,1]),dance=b,study=s,score=score)
                    if score<best[k]:
                        best[k]=score
                        target=SAVE/f'{k}_{seed}.pt'
                        tmp=target.with_suffix('.partial')
                        torch.save(dict(model=net.state_dict(),key=k,seed=seed,step=j+1,score=score,signature=signature),tmp)
                        tmp.replace(target)
                    net.train()
                record['seconds']=round(time.monotonic()-start,1)
                logs.append(record)
                atomic(history,logs)
                print(seed,j+1,record['seconds'],'sec dev dance/study',
                      ' '.join(f"{k} {v['dance']:.3f}/{v['study']:.3f}" for k,v in record['heads'].items()),flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    atomic(done,dict(signature=signature,steps=steps,best=best,parameters={k:sum(p.numel() for p in v.parameters()) for k,v in heads.items()}))

def run(args):
    torch.set_num_threads(4)
    wanted=[seed for seed in args.seeds if not (SAVE/f'train_{seed}.json').exists()]
    if not wanted:return
    assert (SAVE/'pairs.jpg').is_file() and (SAVE/'dance.jpg').is_file()
    train=read_split('train')
    x,y,*other=read_split('dev')
    dev=(x.cuda(),y.cuda(),*other)
    for s in wanted:
        fit(s,train,dev,args.steps,not args.eager)
        torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(seeds))
    p.add_argument('--steps',type=int,default=2048)
    p.add_argument('--eager',action='store_true')
    run(p.parse_args())
