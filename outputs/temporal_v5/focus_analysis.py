"""Paired action-only comparisons. Repeated renders stay with the same dance."""
from experiment import ROOT,CACHE,PAIRED,REAL,lab,D,L,P,torch,np,json,W,sys
from actions import OUT,predict_actions
from infer import combine

MODES=('joint','no6','pure')
def ranked(q,t,limit):
    # One proposal per frame. A wrong sign is a false alarm and misses the true sign.
    order=np.argsort(-abs(q),kind='stable')
    hit=((abs(t)>=.35)&(q*t>0))[order]
    end=np.flatnonzero(np.r_[np.diff(abs(q[order]))!=0,True])+1
    counts=np.cumsum(hit)[end-1]
    ap=np.dot(counts/end,np.diff(np.r_[0,counts]))/np.sum(abs(t)>=.35)
    # Expected hits when ties at the cutoff are resolved uniformly at random.
    hi=np.searchsorted(end,limit)
    below=end[hi-1] if hi else 0
    expected=hit[:below].sum()+hit[below:end[hi]].mean()*(limit-below)
    total=(abs(t)>=.35).sum()
    return dict(signed_ap=float(ap),budget=int(limit),expected_hits=float(expected),
                equal_budget_f1=float(2*expected/(total+limit)))

def scores(q,t,mask,ids):
    unique,index=np.unique(ids,return_inverse=True)
    bygroup=np.eye(len(unique))[index].T
    weights=np.vstack([np.ones(len(unique)),np.random.default_rng(1303).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=5000)])
    def totals(v):return weights@(bygroup@v.sum(1))
    v=mask[:,:,None]
    p=(abs(q)>=.35)&v
    a=(abs(t)>=.35)&v
    hits=totals(p&a&(q*t>0))
    proposals=totals(p)
    positives=totals(a)
    denom=proposals+positives
    f=2*hits/np.where(denom>0,denom,np.nan)
    support=a.sum((0,1))>0
    mae=totals(abs(q-t)*v).mean(1)/totals(mask)
    corr=[np.corrcoef(u,y)[0,1] if u.std()>1e-8 and y.std()>1e-8 else np.nan
          for u,y in zip(q[mask][:,support].T,t[mask][:,support].T)]
    quiet=(abs(t)<.1)&v
    r=dict(macro=np.nanmean(f[:,support],1),mae=mae,
           active_mae=totals(abs(q-t)*a).sum(1)/positives.sum(1),
           signed_recall=hits.sum(1)/positives.sum(1),
           precision=hits.sum(1)/proposals.sum(1),
           quiet_fp=totals(quiet&p).sum(1)/totals(quiet).sum(1))
    for name in ('hip_twist','chest_twist','hip_side','hip_hike','level','turn'):
        col=list(lab['names']).index(name)
        if support[col]:r[name]=f[:,col]
    return r,float(np.nanmean(corr)),int(support.sum())

def report(k,draws=None):
    src=np.load(CACHE/f'focus_{k}.npz')
    result={}
    for domain in ('paired','synthetic'):
        if domain=='paired':t,mask,ids=REAL[:,:,:32],PAIRED['valid'],PAIRED['seq']
        else:t,ids=np.load(P/'targets.npz')['truth'][D:L,:,:32],lab['ids'][D:L];mask=np.ones(t.shape[:2],bool)
        values={};corr={}
        for m in MODES:
            q=src[domain+'_'+m].astype(float)
            values[m],corr[m],count=scores(q,t,mask,ids)
        if draws is not None:draws[domain].append(values)
        rows=dict(groups=len(np.unique(ids)),classes=count,macro_corr=corr)
        if domain=='synthetic':
            rows['matched_count']={}
            for name in ('hip_twist','chest_twist'):
                col=list(lab['names']).index(name)
                limit=int((abs(src[domain+'_joint'][:,:,col])>=.35).sum())
                rows['matched_count'][name]={m:ranked(src[domain+'_'+m][:,:,col].ravel(),t[:,:,col].ravel(),limit) for m in MODES}
        for key in values['joint']:
            r={m:float(values[m][key][0]) for m in MODES}
            for a,b in [('pure','joint'),('no6','joint'),('pure','no6')]:
                d=values[a][key]-values[b][key]
                valid=d[1:][np.isfinite(d[1:])]
                r[a+'-'+b]=[float(d[0]),*np.percentile(valid,[2.5,97.5]).tolist()]
            rows[key]=r
        print(k,domain,'F1',np.round([rows['macro'][m] for m in MODES],5),'pure-joint',np.round(rows['macro']['pure-joint'],5),'corr',np.round(list(corr.values()),4),flush=True)
        result[domain]=rows
    return result

def pooled(draws):
    # All sampling arms see the same test IDs and identical bootstrap draws.
    # Average within each draw. Do not treat the four arms as independent datasets.
    result={}
    for domain,arms in draws.items():
        assert len(arms)==4
        out={}
        for key in arms[0]['joint']:
            v={m:np.mean([arm[m][key] for arm in arms],axis=0) for m in MODES}
            row={m:float(v[m][0]) for m in MODES}
            for a,b in [('pure','joint'),('no6','joint'),('pure','no6')]:
                delta=v[a]-v[b]
                row[a+'-'+b]=[float(delta[0]),*np.nanpercentile(delta[1:],[2.5,97.5]).tolist()]
            out[key]=row
        result[domain]=out
    return result

def hip_check():
    data=np.load(CACHE/'hip.npz')
    r={}
    for i,k in enumerate('ABCD'):
        x=torch.from_numpy(data['features'][:,i])
        r[k]={}
        for mode in MODES:
            q=predict_actions(k,mode,x)
            raw=combine(q,1020,data['starts'])
            if mode=='pure':
                assert raw.shape==(1020,32) and np.isfinite(raw).all()
                np.savetxt(CACHE/f'hip_{k}_actions.csv',
                           np.column_stack([np.arange(1020)/30,raw]),fmt='%.6f',
                           delimiter=',',header=','.join(['seconds',*lab['names']]),comments='')
            r[k][mode]={name:[float(abs(raw[a:b,list(lab['names']).index(name)]).mean()) for a,b in [(90,330),(330,495),(570,810)]] for name in ('hip_twist','chest_twist','level','hip_side')}
    return r

def ambiguity():
    src=np.load(W/'semantic_v5/extra.npz')
    cam=np.load(W/'semantic_v5/back.npz')
    assert np.array_equal(cam['ids'],src['ids'][cam['source']])
    x=cam['labels'];y=src['labels'][cam['source']]
    difference=abs((x[:,:,-1]-y[:,:,-1]+180)%360-180)
    assert np.array_equal(x[:,:,:32],y[:,:,:32]) and difference.min()>179.99
    return dict(pairs=len(x),max_action_delta=0,min_yaw_delta=float(difference.min()),median_yaw_delta=float(np.median(difference)))

if __name__=='__main__':
    pilot='--pilot' in sys.argv
    draws={'paired':[],'synthetic':[]}
    result=dict(ambiguity=ambiguity(),runs={k:report(k,draws) for k in (['legacy'] if pilot else 'ABCD')})
    if not pilot:
        result['average']=pooled(draws)
        result['hip_response']=hip_check()
    (OUT/('pilot.json' if pilot else 'comparison.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
