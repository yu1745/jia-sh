"""Use the existing test masks, score each seed independently, bootstrap by dance."""
from refine import Q,H,P,SEEDS,selection,model,load_tracks,torch,json,np,sys
from evaluate import masks,measures
from train import predictions
from refined_real import write

def paired(x,ids):
    a,b=np.unique(ids,return_inverse=True)
    total=np.bincount(b,weights=np.nan_to_num(x))
    count=np.bincount(b,weights=np.isfinite(x))
    samples=np.random.default_rng(413).integers(len(a),size=(10000,len(a)))
    boot=total[samples].sum(1)/count[samples].sum(1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    return dict(diff=np.nanmean(x),lo=lo,hi=hi,wins=int(sum(total<0)),dances=len(a))

def run(seeds):
    meta=[c for c in json.loads((H/'meta.json').read_text()) if c['role']=='test']
    ids=np.array([c['id'] for c in meta])
    t=np.load(P/'truth.npy')[[c['i'] for c in meta]]
    groups=masks(t,meta)
    bank=load_tracks(meta)
    conf=bank['aux'][:,:,[5,6,11,12],2].mean(2).numpy()
    low=conf<.690313
    for k in ('full','bend','side','crop'):
        groups[k+'_low']=groups[k]&low
        groups[k+'_high']=groups[k]&~low
    runs={};rows=[];summary=[];params=[]
    for mode in 'DEFG':
        r=[]
        for seed in seeds:
            path=(H if mode=='D' else Q)/f'{mode}{seed}'
            y=np.load(path.with_suffix('.npy'))
            assert y.shape==(len(meta),25,12) and np.isfinite(y).all()
            vals=measures(y,t)
            vals['mag']=abs(y[:,:,2])*1000
            r.append(vals)
            log=json.loads(path.with_suffix('.json').read_text())
            params.append(dict(mode=mode,seed=seed,params=log['params'],step=log['chosen'],dev=min(i['rot'] for i in log['history'])))
            for name,m in groups.items():
                rows.append(dict(mode=mode,seed=seed,group=name,**{k:np.nanmean(v[m]) for k,v in vals.items()}))
        runs[mode]={k:np.mean([s[k] for s in r],axis=0) for k in vals}
        for name,m in groups.items():
            rec=dict(mode=mode,group=name,n=int(m.sum()),dances=int(len(np.unique(ids[m.any(1)]))),
                     **{k:np.nanmean(v[m]) for k,v in runs[mode].items()})
            summary.append(rec)
            if name in ['normal','full','bend','deep','crop','side']:
                print(mode,name,np.round([rec[k] for k in ['rot','yaw','step','depth']],3),flush=True)
    tests=[]
    for name,m in groups.items():
        dances=np.broadcast_to(ids[:,None],m.shape)[m]
        for pair in ['ED','FD','GD','GE','GF']:
            for k in ['rot','yaw','step','depth']:
                x=runs[pair[0]][k][m]-runs[pair[1]][k][m]
                tests.append(dict(group=name,pair=pair,metric=k,**paired(x,dances)))
    write('seeds.csv',rows);write('paired.csv',tests)
    write('summary.csv',summary);write('params.csv',params)
    if len(seeds)>1:intervene(bank,groups,t)

@torch.no_grad()
def intervene(bank,groups,t):
    results=[]
    for mode in 'EFG':
        for seed in SEEDS:
            net=model(mode,seed)
            def forward(fixed,omit):
                net.fixed=fixed;net.omit_local=omit
                preds=[];scales=[]
                for v,x,z in zip(bank['E'].split(24),bank['x'].split(24),bank['aux'].split(24)):
                    x=x.cuda();z=z.cuda()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        y=net(x,(v.cuda(),z))
                        if mode in 'FG':scales.append(net.strength(x,z).cpu().numpy())
                    preds.append(predictions(y).cpu().numpy())
                return np.concatenate(preds),np.concatenate(scales) if scales else None
            ref,scale=forward(False,False)
            assert np.allclose(ref,np.load(Q/f'{mode}{seed}.npy'),atol=.0002)
            for adjust in ['unit_gate','no_local']:
                if adjust=='unit_gate' and mode=='E' or adjust=='no_local' and mode=='F':continue
                y,_=forward(adjust=='unit_gate',adjust=='no_local')
                base=measures(ref,t);changed=measures(y,t)
                for name,m in groups.items():
                    results.append(dict(mode=mode,seed=seed,group=name,change=adjust,
                                        gate=np.mean(scale[m]) if scale is not None else '',
                                        rot=base['rot'][m].mean(),adjusted=changed['rot'][m].mean(),
                                        delta=(changed['rot'][m]-base['rot'][m]).mean()))
    write('intervention.csv',results)

if __name__=='__main__':run([203] if 'first' in sys.argv else SEEDS)
