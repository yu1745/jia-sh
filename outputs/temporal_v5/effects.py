"""Paired, dance-level resampling. Negative error differences favor the first arm."""
from pathlib import Path
import numpy as np,json
ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parents[1]/'cache/runs/temporal_v5'
CONTRASTS={'B-A':[-1,1,0,0],'C-B':[0,-1,1,0],'D-C':[0,0,-1,1],
           'C-A':[-1,0,1,0],'D-A':[-1,0,0,1]}
def wrap(x):return (x+180)%360-180
def compare(ref,mask,ids,actions,pred,names):
    ids,index=np.unique(ids,return_inverse=True)
    group=np.eye(len(ids))[index].T
    rng=np.random.default_rng(1303)
    weights=np.concatenate([np.ones((1,len(ids))),rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000)])
    def totals(v):
        return weights@(group@v.sum(1))
    def average(u,m):
        den=totals(m)
        return totals(u*m)/np.where(den>0,den,np.nan)
    dy=lambda a:wrap(a[:,30:,-1]-a[:,:-30,-1])
    turning=mask[:,30:]&mask[:,:-30]&(abs(dy(ref))>=35)
    result={'groups':len(ids),'windows':len(ref),'frames':int(mask.sum()),'turning_pairs':int(turning.sum())}
    vals={}
    def add(key,v):vals.setdefault(key,[]).append(v)
    y=ref[:,:,:32]
    active=(abs(y)>=.35)&mask[:,:,None]
    support=active.sum((0,1))>0
    positives=totals(active.astype(float))
    result['classes_with_positive_support']=int(support.sum())
    for k in 'ABCD':
        q=actions[k];a=pred[k]
        e=abs(a-ref[:,:,-6:])
        e[:,:,5]=abs(wrap(a[:,:,5]-ref[:,:,-1]))
        add('combined',average((e/[1,1,1,48,85,180]).mean(2),mask))
        add('translation',average(e[:,:,:3].mean(2),mask))
        for i,name in enumerate(('x','y','z','roll','pitch','yaw')):add(name,average(e[:,:,i],mask))
        add('turn',average(abs(wrap(dy(a)-dy(ref))),turning))
        add('flip',average((e[:,:,5]>90).astype(float),mask))
        add('actions',average(abs(q-y).mean(2),mask))
        p=(abs(q)>=.35)&mask[:,:,None]
        hit=totals((p&active&(q*y>0)).astype(float))
        den=positives+totals(p.astype(float))
        f1=2*hit/np.where(den>0,den,np.nan)
        add('macro',np.nanmean(f1[:,support],1))
        for key in ('hip_twist','chest_twist','hip_side','turn'):
            col=names.index(key)
            if support[col]:add(key+'_f1',f1[:,col])
    for key,v in vals.items():
        scores=np.array(v)
        r={'arms':dict(zip('ABCD',scores[:,0].tolist()))}
        for label,coeff in CONTRASTS.items():
            idx=np.flatnonzero(coeff)
            z=np.array(coeff)[idx]@scores[idx]
            valid=z[1:][np.isfinite(z[1:])]
            r[label]=dict(difference=float(z[0]),ci95=np.percentile(valid,[2.5,97.5]).tolist(),
                          valid_draws=len(valid))
        result[key]=r
    return result

def main():
    from experiment import PAIRED,REAL,truth,D,L,lab
    runs={k:np.load(CACHE/f'pred_{k}.npz') for k in 'ABCD'}
    out={}
    for domain in ['synthetic','paired']:
        if domain=='paired':ref,mask,ids=REAL,PAIRED['valid'],PAIRED['seq']
        else:ref,ids=truth[D:L],lab['ids'][D:L];mask=np.ones(ref.shape[:2],bool)
        for phase in ('best','joint'):
            name=phase+'_'+domain
            pred={k:r[name].astype(float) for k,r in runs.items()}
            actions={k:r[name+'_actions'].astype(float) for k,r in runs.items()}
            values=compare(ref,mask,ids,actions,pred,list(lab['names']))
            out[name]=values
            print(name)
            for metric in ('combined','yaw','turn','macro','hip_twist_f1'):
                if metric in values:print(metric,np.round(list(values[metric]['arms'].values()),5))
            for k in 'ABCD':
                r=json.loads((ROOT/f'metrics_{k}.json').read_text())['metrics'][name]
                assert abs(r['combined']-values['combined']['arms'][k])<.00005
                assert abs(r['yaw_motion_turning']-values['turn']['arms'][k])<.001
    out['matches']=[json.loads(p.read_text()) for p in sorted(CACHE.glob('match_*.json'))]
    assert len(out['matches'])==8
    (ROOT/'effects.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
