"""One-way probes only. Neither labels nor the readout affect discovery or training."""
import numpy as np
from corpus import *
def diagnostics(q,t,mask):
    q=q[mask].astype('d')
    t=t[mask].astype('d')
    result={}
    for i,name in enumerate(lab['names']):
        a=q[:,i]; b=t[:,i]
        positive=abs(b)>=.35
        fire=abs(a)>=.35
        match=positive&fire&(a*b>0)
        corr=float(np.corrcoef(a,b)[0,1]) if min(a.std(),b.std())>1e-8 else None
        order=np.argsort(-abs(a),kind='stable')
        hits=(positive&(a*b>0))[order]
        ap=(np.cumsum(hits)/np.arange(1,len(a)+1))[hits].sum()/max(1,positive.sum())
        result[str(name)]=dict(positive=int(positive.sum()),triggered=int(fire.sum()),
            correlation=corr,mae=float(abs(a-b).mean()),ap=float(ap) if positive.any() else None,
            f1=float(2*match.sum()/(positive.sum()+fire.sum())) if positive.any() else None)
    return result

def teacher():
    from student import codes,probe,decoded,truth
    t=codes()
    test=t[D:L]
    # Only the first appearance per held-out dance for the teacher.
    assert np.array_equal(test[:65].numpy(),test[65:130].numpy())
    assert np.array_equal(test[:65].numpy(),test[130:].numpy())
    q=decoded(test[:65],probe(t))
    y=truth[D:D+65,:,:32]
    mask=np.ones(y.shape[:2],bool)
    result=diagnostics(q,y,mask)
    control=diagnostics(np.roll(q,1,axis=0),y,mask)
    dump(LOG/'teacher_probe.json',dict(heldout=result,shuffled=control))
    for k in ('hip_twist','chest_twist','level','arm_up','turn','hip_side'):
        print(k,result[k],control[k]['correlation'],flush=True)
if __name__=='__main__':teacher()
