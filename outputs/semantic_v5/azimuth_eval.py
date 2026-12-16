"""Report fixed-camera azimuth trials on three disjoint-from-training views, with paired ID intervals."""
from evaluate import *
tags=['views','four','repeat','random360']
out=ROOT/'random360'
def metrics(y,a):
    def sums(v):return v.reshape(-1,65,v.shape[-1]).sum((0,2))
    t=y[:,:,39]
    def motion(k):return wrap(k[:,30:]-k[:,:-30])
    active=abs(motion(t))>=35
    err=abs(wrap(motion(a)-motion(t)))
    return {'yaw':(sums(abs(wrap(t-a))),sums(np.ones_like(a))),
        'turn':(sums(err*active),sums(active)),
        'flip':(sums(abs(wrap(t-a))>90),sums(np.ones_like(a)))}
def check_inputs():
    order=np.load(F/'keep.npy')
    az=np.load(F/'azimuth.npz')
    ix=az['source']
    assert set(ix)<=set(order)
    orig=np.load(F/'extra.npz')
    assert np.array_equal(az['labels'][:,:,:32],orig['labels'][ix,:,:32])
    assert np.array_equal(az['ids'],orig['ids'][ix])
    print('matched',len(ix),len(set(ix)))
@torch.inference_mode()
def run():
    check_inputs()
    sel={}
    for tag in tags:
        logs=json.loads((ROOT/tag/'history.json').read_text())
        assert logs[-1]['step']==1500
        row=max(logs,key=lambda r:r['utility'])
        sel[tag]={k:row[k] for k in ('step','utility','dev')}
    print(sel)
    t=lab['labels'][D:]
    tb=t[:65].copy();tb[:,:,32:36]*=-1;tb[:,:,39]-=180
    oblique=np.load(F/'oblique.npz')
    assert np.array_equal(oblique['ids'],lab['ids'][D:D+65])
    assert np.array_equal(lab['ids'][D:],np.tile(oblique['ids'],3))
    data={'original':(read(lab['idx'][D:]),t),'opposite':(torch.from_numpy(np.load(F/'paired.npy')),tb),
        'oblique':(torch.from_numpy(np.load(F/'oblique.npy')),oblique['labels'])}
    for _,y in data.values():
        u=torch.from_numpy(y)
        assert (decode(u[:,:,:K+2],torch.tensor(mix))-target(u)).abs().max()<.0001
    stats_by_model={};rows={}
    for tag in tags:
        net=net_for(tag)
        stats_by_model[tag]={};rows[tag]={}
        for name,(x,y) in data.items():
            q,a=convert(forward(net,x))
            if tag in tags[:2] and name=='original':
                assert np.allclose(q,np.load(ROOT/tag/'prediction.npz')['q'],atol=.001)
            stats_by_model[tag][name]=report(q,a,y)
            rows[tag][name]=metrics(y,a[:,:,5])
            print(tag,name,metrics_line(stats_by_model[tag][name]))
            if tag in tags[2:]:np.savez(ROOT/tag/f'{name}.npz',q=q,axes=a,names=names)
    rng=np.random.default_rng(20261216)
    draw=rng.integers(65,size=(5000,65))
    ci={}
    for base in tags[:-1]:
        pairs=ci[base]={}
        for name in data:
            pairs[name]={}
            for k,(u,n) in rows[base][name].items():
                v,m=rows['random360'][name][k]
                assert np.array_equal(n,m)
                d=v-u
                boot=d[draw].sum(1)/n[draw].sum(1)
                pairs[name][k]=dict(difference=float(d.sum()/n.sum()),ci95=np.quantile(boot,[.025,.975]).tolist(),n=int((n>0).sum()),better=int((d<0).sum()))
            print('relative to',base,name,pairs[name]['turn'])
    (out/'comparison.json').write_text(json.dumps(dict(dev=sel,results=stats_by_model,random_minus=ci),indent=2,allow_nan=False))
if __name__=='__main__':run()
