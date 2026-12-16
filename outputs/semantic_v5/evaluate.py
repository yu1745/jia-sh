"""Report all variants without selecting on test. Paired test and real video never enter training."""
from train_main import *
from predict import convert,forward,combine,encode_hip,stats,err,videos
F=W/'semantic_v5'
lab=np.load(P/'labels.npz')
D=int(lab['dev_end'])
variants=['long','balance','clean','expand','views','four']
def net_for(tag):
    model=Model()
    folder=V4 if tag=='v4' else ROOT/tag
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    return model.eval().cuda()
def wrap(x):return (x+180)%360-180
def report(q,a,t,mask=None):
    if mask is None:mask=np.ones(t.shape[:2],bool)
    # Relative yaw change over 1 s. Restrict both endpoints to the requested view.
    dy=lambda u:wrap(u[:,30:,-1]-u[:,:-30,-1])
    delta=wrap(dy(a)-dy(t))
    valid=mask[:,30:]&mask[:,:-30]
    turning=valid&(abs(dy(t))>=35)
    active=abs(t[:,:,10])>=.35
    e=abs(wrap(a[:,:,5]-t[:,:,-1]))
    out=dict(frames=int(mask.sum()),yaw_motion_1s=float(abs(delta[valid]).mean()),
        yaw_motion_turning=float(abs(delta[turning]).mean()) if turning.any() else None,
        turning_pairs=int(turning.sum()),turn_yaw=float(e[mask&active].mean()) if (mask&active).any() else None,
        flip_rate=float((e[mask]>90).mean()),axes=err(a[mask],t[mask][:,-6:]),actions={})
    for k,key in enumerate(names):
        u=q[mask][:,k];v=t[mask][:,k]
        values=stats(u,v)
        values['quiet_fp']=float((abs(u[abs(v)<.1])>=.35).mean()) if (abs(v)<.1).any() else None
        out['actions'][str(key)]=values
    out['macro']=float(np.mean([v['f1'] for v in out['actions'].values() if v['f1'] is not None]))
    return out
def metrics_line(r):
    return np.round([r['axes'][5],r['yaw_motion_turning'] or 0,r['macro'],*[r['actions'][names[k]]['f1'] or 0 for k in (13,7,2,15,10)]],4)
@torch.inference_mode()
def run():
    runs=variants if '--partial' not in sys.argv else variants[:-1]
    sel={}
    for mode in runs:
        path=ROOT/mode
        log=json.loads((path/'history.json').read_text())
        assert log[-1]['step']==1500
        row=max(log,key=lambda v:v['utility'])
        sel[mode]={k:row[k] for k in ('step','utility','dev')}
    winner=max(sel,key=lambda k:sel[k]['utility'])
    print('dev selection',winner,sel[winner])
    if len(runs)==len(variants):
        (ROOT/'selection.json').write_text(json.dumps(dict(runs=sel,winner=winner),indent=2))
    t=lab['labels'][D:]
    x=read(lab['idx'][D:])
    xb=torch.from_numpy(np.load(F/'paired.npy'))
    assert len(x)==195 and len(xb)==65
    tb=t[:65].copy();tb[:,:,32:36]*=-1;tb[:,:,39]-=180
    assert (decode(torch.tensor(tb[:,:,:K+2]),torch.tensor(mix))-target(torch.tensor(tb))).abs().max()<.0001
    front_mask=abs(np.arctan2(t[:65,:,32],t[:65,:,33]))<np.pi/4
    result={}
    for mode in ['v4']+runs:
        net=net_for(mode)
        q,a=convert(forward(net,x))
        qb,ab=convert(forward(net,xb))
        if mode=='v4':
            assert np.allclose(q,np.load(V4/'prediction.npz')['q'],atol=.001)
        else:
            np.savez(ROOT/mode/'prediction.npz',q=q,pred=a,qb=qb,predb=ab,ids=lab['ids'][D:],names=names)
        out=result[mode]=dict(test=report(q,a,t),paired_all=report(qb,ab,tb),
            front=report(q[:65],a[:65],t[:65],front_mask),back=report(qb,ab,tb,front_mask),
            pair_yaw_error=float(abs(wrap(ab[:,:,5]-a[:65,:,5]+180)).mean()))
        print(mode,metrics_line(out['test']),metrics_line(out['paired_all']),round(out['pair_yaw_error'],2))
    (ROOT/('comparison.json' if len(runs)==len(variants) else 'partial.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
@torch.inference_mode()
def real():
    winner=json.loads((ROOT/'selection.json').read_text())['winner']
    if '--four' in sys.argv:winner='four'
    if '--random360' in sys.argv:winner='random360'
    samples=np.load(W/'semantic_v4/samples_v4.npz')
    xx=read(np.load(P/'all.npz')['idx'][samples['rows']])
    home=ROOT/winner if winner in ('four','random360') else ROOT
    path=home/'real';path.mkdir(exist_ok=True)
    net=net_for(winner)
    oq,oa=convert(forward(net,xx))
    for i,q,a in zip(samples['rows'],oq,oa):
        np.savez(path/f'row{i}.npz',axes=a,strength=q,names=names)
    diag={}
    for key,file,n,flt in [*videos,('hip',None,1020,None)]:
        ref=np.load(V4/f'real/{key}.npz')
        starts=ref['starts']
        if key=='hip':
            x,s=encode_hip();assert np.array_equal(s,starts)
        else:x=torch.from_numpy(np.load(W/f'semantic_v3/{key}.npy'))
        q,a=convert(torch.tensor(combine(forward(net,x).numpy(),n,starts),dtype=torch.float32))
        assert np.isfinite(a).all() and np.isfinite(q).all()
        np.savez(path/f'{key}.npz',axes=a,strength=q,names=names,starts=starts)
        diag[key]={}
        for tag,u in [('v4',ref['strength']),('v5',q)]:
            v=u[:,[2,13,7,15]]
            row=diag[key][tag]=dict(count=(abs(v)>=.35).sum(0).tolist(),avg=abs(v).mean(0).tolist())
            if key=='hip':
                for i,j in [(90,300),(330,495),(600,720),(810,960)]:
                    row[str(i)]=abs(v[i:j]).mean(0).tolist()
            if key=='occlusion':
                row['peaks']=v[[285,315,1470,1485,2180]].tolist()
            print(key,tag,row['count'],np.round(row['avg'],3))
    (home/'real_summary.json').write_text(json.dumps(diag,indent=2))
if __name__=='__main__':
    if '--real' in sys.argv:real()
    else:run()
