"""Paired evaluation at fixed steps, using one global trigger threshold fitted on dev per size."""
from sweep import HERE,LOG,CACHE,CONFIG,build,features,D,N,L,torch,np,json,sys
from experiment import truth,lab,REAL,PAIRED
from focus_analysis import scores,ranked

def diagnose(q,y,threshold):
    active=abs(y)>=.35
    fire=abs(q)>=threshold
    correct=active&fire&(q*y>0)
    denom=active.sum(0)+fire.sum(0)
    f=2*correct.sum(0)/np.maximum(denom,1)
    return dict(macro=float(f[active.any(0)].mean()),precision=float(correct.sum()/max(1,fire.sum())),
                recall=float(correct.sum()/active.sum()),hip=float(f[13]) if active[:,13].any() else None)

def training(size):
    records={}
    for phase in ('pre','final'):
        path=CACHE/f'C_pure_{phase}.json' if size=='S' else LOG/f'{size}_pure_{phase}.json'
        history=json.loads(path.read_text())
        assert history[-1]['step']==(2125 if phase=='pre' else 1500)
        records[phase]=[dict(step=r['step'],train=r['loss'][1],dev=r['dev']) for r in history]
    return records

def aggregate(q,y,mask,ids,baseline,cut):
    draws,corr,k=scores(q,y,mask,ids)
    z=q[mask];t=y[mask];base=baseline[mask]
    rank={}
    for col,name in enumerate(lab['names']):
        if (abs(t[:,col])>=.35).any():
            budget=int((abs(base[:,col])>=.35).sum())
            rank[str(name)]=ranked(z[:,col],t[:,col],budget)
    assert len(rank)==k
    summary={key:float(v[0]) for key,v in draws.items()}
    for key in ('signed_ap','equal_budget_f1'):
        summary[key]=float(np.mean([r[key] for r in rank.values()]))
    summary.update(corr=corr,classes=k,calibrated=diagnose(z,t,cut),hip_ranking=rank.get('hip_twist'))
    return draws,summary

@torch.inference_mode()
def evaluate(sizes):
    assert sizes[0]=='S'
    base=np.load(CACHE/'focus_C.npz')
    out={}
    for size in sizes:
        net=build(size,'final')
        out[size]=dict(params=sum(p.numel() for p in net.parameters()),config=CONFIG[size],curve=training(size))
    for stage in ('pre','final'):
        models={size:build(size,stage).cuda().eval() for size in sizes}
        result={}
        for domain,idx in [('dev',np.arange(N,D)),('synthetic',np.arange(D,L)),('paired',None)]:
            if idx is None:y,mask,ids=REAL[:,:,:32],PAIRED['valid'],PAIRED['seq']
            else:
                y=truth[idx,:,:32];mask=np.ones(y.shape[:2],bool);ids=lab['ids'][idx]
            x=features('C',idx);draws={}
            for size,net in models.items():
                q=torch.cat([net(b.cuda()) for b in x.split(16)]).cpu().numpy()
                assert np.isfinite(q).all() and q.shape==y.shape
                if size=='S':
                    if domain!='dev' and stage=='final':
                        np.testing.assert_allclose(q,base[domain+'_pure'],atol=.001,rtol=0)
                    baseline=q
                if domain=='dev':
                    grid=[(diagnose(q[mask],y[mask],i/100)['macro'],i/100) for i in range(10,61)]
                    result[size]={'threshold':max(grid)[1],'dev_macro':diagnose(q[mask],y[mask],.35)['macro']}
                    continue
                draws[size],summary=aggregate(q.astype(float),y,mask,ids,baseline,result[size]['threshold'])
                result[size][domain]=summary
                if size!='S':
                    intervals={}
                    for key,r in draws[size].items():
                        d=r-draws['S'][key]
                        intervals[key]=[float(d[0]),*np.nanpercentile(d[1:],[2.5,97.5]).tolist()]
                    summary['difference_to_S']=intervals
                print(stage,domain,size,'macro,calibrated,ap,matched,hip,MAE',np.round([summary['macro'],
                      summary['calibrated']['macro'],summary['signed_ap'],summary['equal_budget_f1'],
                      summary.get('hip_twist',0),summary['mae']],5),flush=True)
            del x
        for size in sizes:out[size][stage]=result[size]
        del models
    dest=HERE/'comparison.json' if tuple(sizes)==tuple(CONFIG) else LOG/'interim.json'
    dest.write_text(json.dumps(out,indent=2,allow_nan=False),newline='\n')

if __name__=='__main__':evaluate(sys.argv[1:] or list(CONFIG))
