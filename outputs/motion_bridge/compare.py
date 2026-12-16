"""Preserve original six axes as baseline. Only the two arm responses may change in a hybrid."""
from probe import *
B=HERE.parent/'semantic_proto'
def blend(f,n,starts):
    out=np.zeros((n,15));total=np.zeros((n,1))
    w=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
    for i,chunk in zip(starts,f):
        total[i:i+240]+=w
        out[i:i+240]+=chunk*w
    return gaussian_filter1d(out/total,1.3,axis=0)
def verify_detail(y,source):
    a=actions(torch.tensor(y,dtype=torch.float32))
    v=axes(decode(a,torch.tensor(ev.mix)).numpy())
    assert np.isfinite(v).all()
    return dict(axes=v,strength=a.numpy()[:,:13],raw=y)
def diagnostic(folder):
    regular=audit.events(folder)
    extra=audit.events(folder,True)
    result={group:audit.report([r for r in regular if r['subset']==group]) for group in ('main','extra')}
    result['all']=audit.report(regular)
    # Distinguish opposing sweeps from signed horizontal examples.
    with (audit.A/'extra.csv').open(encoding='utf-8-sig') as file:
        meta={r['id']:r for r in audit.csv.DictReader(file)}
    result['lateral']=audit.report([r for r in extra if meta[r['id']]['direction']!='opposing'])
    result['opposing_response']=audit.report([r for r in extra if meta[r['id']]['direction']=='opposing'])
    return result
@torch.inference_mode()
def run():
    base=np.load(B/'prediction.npz')['q']
    y=np.load(W/'semantic_proto/labels.npz')['labels'][1806:]
    out={'baseline':dict(audit=diagnostic(B/'real'),metrics=ev.measures(base,y))}
    assert abs(out['baseline']['metrics']['mae'][-1]-8.215)<.01
    for name in sorted(HERE.glob('probe_*_test.json')):
        tag=name.stem[:-5]
        if 'teacher' in tag:continue
        model=tag[6:].removesuffix('_balanced')
        folder=P/tag
        folder.mkdir(exist_ok=True)
        width={'grid':1312,'h':160}.get(model,48)
        test=loadprobe(tag,width)
        for src in ('first','second','occlusion','wide'):
            v=np.load(P/f'hold_{src}.npz')
            ref=np.load(B/f'real/{src}.npz')
            pred=test(feature(model,torch.tensor(v['rgb'],device=D))).cpu().numpy()
            raw=blend(pred,len(ref['axes']),v['starts'])
            np.savez(folder/f'{src}.npz',**verify_detail(raw,src))
        pred=actions(torch.tensor(np.load(P/(tag+'.npy')))).numpy()
        m=ev.measures(pred,y)
        joined=base.copy()
        joined[:,:,11:13]=pred[:,:,11:13]
        hybrid=ev.measures(joined,y)
        results=diagnostic(folder)
        out[tag]=dict(audit=results,metrics=m,hybrid=hybrid)
    (HERE/'action_comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for k,row in out.items():
        a=row['audit']['all'];b=row['audit']['lateral']['arm_side']
        print(k,'side,stable,FP',b['hit'][0],b['stable_hit'][0],b['false_alarm'][0],'up,FP',a['arm_up']['hit'][0],a['arm_up']['false_alarm'][0],
                'test F1',*[round(row['metrics']['rules'][act]['f1'] or 0,3) for act in ['arm_side','arm_up']])
if __name__=='__main__':run()
