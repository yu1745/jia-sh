"""Motion-cluster bootstrap. Keep repeated appearances of an ID together."""
from pathlib import Path
import numpy as np,json
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
lab=np.load(W/'semantic_v4/labels.npz')
y=lab['labels'][int(lab['dev_end']):]
ids=lab['ids'][int(lab['dev_end']):]
assert np.array_equal(ids,np.tile(ids[:65],3)) and len(set(ids))==65
def wrap(x):return (x+180)%360-180
def diff(x):return wrap(x[:,30:]-x[:,:-30])
def summary(v,goal):
    e=abs(wrap(v-goal));d=abs(wrap(diff(v)-diff(goal)));mask=abs(diff(goal))>=35
    def add(a):return a.reshape(-1,65,a.shape[-1]).sum((0,2))
    return {'yaw':(add(e),add(np.ones_like(e))),'turn':(add(d*mask),add(mask))}
def store(mode):
    p=np.load(H/mode/'prediction.npz')
    return {'original':summary(p['pred'][:,:,5],y[:,:,39]),'opposite':summary(p['predb'][:,:,5],y[:65,:,39]-180)}
draw=np.random.default_rng(20261216).integers(65,size=(5000,65))
out={}
for first,second in [('expand','views'),('views','four'),('expand','four')]:
    key=second+'_minus_'+first
    out[key]={}
    a,b=store(first),store(second)
    for view in a:
        for metric in a[view]:
            val,den=a[view][metric];v,d=b[view][metric]
            assert np.array_equal(den,d)
            change=v-val
            delta=change[draw].sum(1)/den[draw].sum(1)
            out[key][view+'_'+metric]=dict(degrees=float(change.sum()/den.sum()),ci95=np.quantile(delta,[.025,.975]).tolist(),improved=int((change<0).sum()),n=int((den>0).sum()))
    print(key,np.round([[v['degrees'],*v['ci95']] for v in out[key].values()],2))
(H/'bootstrap.json').write_text(json.dumps(out,indent=2))

