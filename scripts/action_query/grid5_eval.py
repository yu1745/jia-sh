"""One locked test pass per head and checkpoint, with paired bootstrap over clips."""
from grid5_fit import read_split
from grid5_model import *
from grid5_data import NAMES
import sys
import json

def stats(k,p,t,crop,yaw):
    e=abs(diff(k,p,t))
    f=lambda x:round(float(x),5)
    b=lambda mask:f(e[mask].mean()) if mask.any() else None
    d=dict(mae=f(e.mean()),p90=f(np.percentile(e,90)),front=b(abs(yaw)<60),
           side=b((abs(yaw)>=60)&(abs(yaw)<120)),back=b(abs(yaw)>=120),
           crop=b(crop),full=b(~crop))
    if k=='yaw':
        d['over_90_pct']=f(100*(e>90).mean())
        d['over_30_pct']=f(100*(e>30).mean())
    elif k in ('pitch','roll','base_pitch'):
        active=abs(t)>=6
        if active.any():
            d.update(direction_pct=f(100*(p[active]*t[active]>0).mean()),strong=b(active),
                     gain=f(np.sum(t*p)/np.sum(t*t)))
        off=abs(t)<=1
        if off.any():d.update(neutral_fp_pct=f(100*(abs(p[off])>=5).mean()))
    else:
        pos=t>=.5;hit=p>=.5;tp=(pos&hit).sum()
        d.update(precision=f(tp/max(1,hit.sum())),recall=f(tp/max(1,pos.sum())),
                 f1=f(2*tp/max(1,pos.sum()+hit.sum())))
    return d

def results(pred,y,crop):
    return {k:stats(k,p,y[:,:,NAMES.index(k) if k!='base_pitch' else 0],crop,y[:,:,1]) for k,p in pred.items()}

def estimate():
    assert all((SAVE/f'train_{s}.json').exists() for s in seeds)
    x,t,n,m,crop,kind=read_split('test',legacy=False)
    y=t.transpose(1,2).numpy()
    estimates={}
    for k in TASKS:
        estimates[k]=predict(k,[load(k,s) for s in seeds],x)
    prev=predict('roll',[model('roll',s,True).cuda().eval() for s in seeds],x)
    assert np.isfinite(np.stack(list(estimates.values()))).all()
    np.savez(SAVE/'test.npz',y=y,crop=crop,kind=kind,prev=prev,**estimates)
    reports={}
    splits={'dance':kind=='dance','study':kind!='dance'}
    for family in sorted(set(kind)-{'dance'}):splits[family]=kind==family
    for name,mask in splits.items():
        reports[name]=dict(windows=int(mask.sum()),**results({k:v[mask] for k,v in estimates.items()},y[mask],crop[mask]))
        reports[name]['previous_roll']=stats('roll',prev[mask],y[mask,:,2],crop[mask],y[mask,:,1])
        print(name,{k:r['mae'] for k,r in reports[name].items() if isinstance(r,dict)},flush=True)
    atomic(SAVE/'test.json',reports)

def compare():
    with np.load(SAVE/'test.npz') as z,np.load(SAVE/'matched.npz') as old:
        idx=old['idx'];p=old['p']
        assert np.unique(idx).size==64
        assert old['revised'].shape==p.shape and np.isfinite(old['revised']).all()
        assert old['cos'].min()>.985
        reports={}
        for name,mask in [('dance',idx<256),('study',idx>=256)]:
            j=idx[mask]
            data=z['y'][j];c=z['crop'][j]
            a={k:p[mask,:,i] for i,k in enumerate(NAMES[:5])}
            b={k:old['revised'][mask,:,i] for i,k in enumerate(a)}
            r=dict(old=results(a,data,c),new=results(b,data,c),windows=len(j),bootstrap={})
            for i,k in enumerate(a):
                t=data[:,:,i]
                delta=(abs(diff(k,a[k],t))-abs(diff(k,b[k],t))).mean(1)
                if name=='study':delta=delta.reshape(-1,2).mean(1)
                boot=np.random.default_rng(81471).choice(delta,size=(5000,len(delta))).mean(1)
                r['bootstrap'][k]=[float(delta.mean()),*np.percentile(boot,[2.5,97.5]).tolist()]
            reports[name]=r
            print(name,[(k,r['old'][k]['mae'],r['new'][k]['mae']) for k in a],flush=True)
        atomic(SAVE/'comparison.json',reports)

if __name__=='__main__':
    torch.set_num_threads(3)
    if '--compare' in sys.argv:compare()
    else:estimate()
