"""Evaluate the frozen encoder test on the unchanged V4 holdout."""
from train import *
sys.path.insert(0,str(ROOT.parent/'semantic_v5'))
sys.path.insert(1,str(ROOT.parent/'semantic_v4'))
from evaluate import report,metrics_line,wrap
from predict import convert,forward
modes=['vjepa','resnext','resnext4']
data=np.load(P/'labels.npz')
D=int(data['dev_end'])
t=data['labels'][D:]
assert len(t)==195 and np.array_equal(data['ids'][D:],np.tile(data['ids'][D:D+65],3))
@torch.inference_mode()
def run(mode):
    base=ROOT/mode
    history=json.loads((base/'history.json').read_text())
    assert history[-1]['step']==2500
    best=max(history,key=lambda r:r['utility'])
    m=make(mode)
    m.load_state_dict(torch.load(base/'best.pt',map_location='cpu',weights_only=True))
    m.eval()
    if mode=='resnext4':
        assert np.array_equal(np.load(CACHE/'deep_rows.npy'),data['source_rows'][D:])
        x=torch.from_numpy(np.load(CACHE/'deep_test.npy'))
    else:x=bank(mode,D,D+len(t))
    assert len(x)==len(t)
    q,a=convert(forward(m,x))
    assert np.isfinite(a).all() and np.isfinite(q).all()
    np.savez(base/'prediction.npz',q=q,axes=a,names=names,ids=data['ids'][D:])
    stats=report(q,a,t)
    stats.update(step=best['step'],utility=best['utility'],dev=best['dev'],parameters=sum(p.numel() for p in m.parameters()))
    (base/'test.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(mode,best['step'],metrics_line(stats),stats['axes'],flush=True)
def compare():
    draw=np.random.default_rng(216).integers(65,size=(5000,65))
    ref=np.load(ROOT/'vjepa/prediction.npz')
    out={}
    def totals(v):return v.reshape(3,65,-1).sum((0,2))
    def agg(v):
        a=v['axes'];q=v['q']
        delta=lambda v:wrap(v[:,30:]-v[:,:-30])
        turn=abs(delta(t[:,:,39]))>=35
        e=abs(wrap(delta(a[:,:,5])-delta(t[:,:,39])))
        res={'yaw':(totals(abs(wrap(a[:,:,5]-t[:,:,39]))),totals(np.ones_like(a[:,:,5]))),
            'turn_error':(totals(e*turn),totals(turn))}
        for k in (13,7,10,2,15):
            act,pred=abs(t[:,:,k])>=.35,abs(q[:,:,k])>=.35
            good=act&pred&(t[:,:,k]*q[:,:,k]>0)
            res[str(names[k])+'_f1']=(2*totals(good),totals(act)+totals(pred))
        return res
    base=agg(ref)
    for mode in modes[1:]:
        data=agg(np.load(ROOT/mode/'prediction.npz'))
        output=out[mode]={}
        for metric,(u,n) in data.items():
            v,m=base[metric]
            val=lambda a,b:a[draw].sum(1)/b[draw].sum(1).clip(1)
            diff=val(u,n)-val(v,m)
            output[metric]=dict(delta=float(u.sum()/n.sum()-v.sum()/m.sum()),ci95=np.quantile(diff,[.025,.975]).tolist())
        print(mode,output['yaw'],output['turn_error'])
    (ROOT/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':
    for mode in sys.argv[1:] or modes:
        if mode=='compare':compare()
        else:run(mode)
    if len(sys.argv)==1:compare()
