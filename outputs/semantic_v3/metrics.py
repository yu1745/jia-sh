"""Evaluate without selecting on held-out clips. Thresholds, signs and labels are fixed."""
from scorer import *
B=HERE.parent/'semantic_proto'
def stats(q,y):
    # Signed events require a direction match.
    active=abs(y)>=.35
    pred=abs(q)>=.35
    hit=active&pred&(q*y>0)
    den=active.sum()+pred.sum()
    return dict(active=int(active.sum()),pred=int(pred.sum()),hit=int(hit.sum()),
        f1=float(2*hit.sum()/den) if den else None,
        corr=float(np.corrcoef(q,y)[0,1]) if min(q.std(),y.std())>1e-7 else None,
        mae=float(abs(y-q).mean()))
def err(q,t):
    e=abs(q-t)
    e[:,-1]=abs((q[:,-1]-t[:,-1]+180)%360-180)
    return list(map(float,e.mean(0)))
def evaluate(y,q,old,pred,old_axes,mask):
    desc={}
    labels=y[mask]
    desc['frames']=len(labels)
    desc['actions']={k:stats(q[mask][:,i],labels[:,i]) for i,k in enumerate(names)}
    desc['v2_on_v3']={names[i]:stats(old[mask][:,i],labels[:,i]) for i in [0,2,3,4,5,8,11,12]}
    desc['v3_axes_mae']=err(pred[mask],labels[:,-6:])
    desc['v2_axes_mae']=err(old_axes[mask],labels[:,-6:])
    desc['subsets']={}
    level=labels[:,3]>=.35
    hip=abs(labels[:,13])>=.35
    ch=abs(labels[:,7])>=.35
    for name,m in [('low_twist',level&hip),('standing_twist',~level&hip),('low_no_twist',level&~hip),
                   ('chest_only',ch&~hip),('turn_no_twist',(abs(labels[:,10])>=.35)&~hip)]:
        row={'frames':int(m.sum())}
        if m.any():
            row.update(hip_twist=stats(q[mask][m,13],labels[m,13]),
                level=stats(q[mask][m,3],labels[m,3]),old_level=stats(old[mask][m,3],labels[m,3]))
        desc['subsets'][name]=row
    return desc
def run():
    lab=np.load(P/'labels.npz')
    syn=np.load(HERE/'prediction.npz')
    v2=np.load(B/'prediction.npz')
    y=lab['labels'][1806:]
    assert np.array_equal(syn['ids'],v2['ids']) and np.array_equal(syn['ids'],lab['ids'][1806:])
    res={}
    for k,i,j in [('seen',0,65),('other',65,195),('all',0,195)]:
        m=np.zeros(y.shape[:2],bool);m[i:j]=True
        d=evaluate(y,syn['q'],v2['q'],syn['pred'],v2['pred'],m)
        d['v2_against_old']=err(v2['pred'][m],v2['gt'][m])
        d['v3_against_old']=err(syn['pred'][m],v2['gt'][m])
        res[k]=d
    data=np.load(P/'paired_labels.npz')
    paired=np.load(HERE/'paired.npz')
    mask=data['valid']
    res['mocap']=evaluate(data['y'],paired['q'],paired['old'],paired['pred'],paired['old_axes'],mask)
    for k in ['all','mocap']:
        d=res[k]
        print(k,'MAEs on v3',np.round([d['v2_axes_mae'],d['v3_axes_mae']],4))
        for a in ('level','hip_twist','hip_side','chest_twist','bounce','drop','rise','arm_up','turn'):
            r=d['actions'][a]
            print(a,r['active'],r['pred'],'F1',round(r['f1'] or 0,3),'corr',round(r['corr'] or 0,3),'old',d['v2_on_v3'].get(a,{}).get('f1'))
        print('low + twist',d['subsets']['low_twist'])
    res['real']={}
    for n in ('first','second','occlusion','wide'):
        res['real'][n]={}
        for v,f in [('v2',B/'real'),('paired',HERE.parent/'motion_bridge/six_compare'),('v3',HERE/'real')]:
            z=np.load(f/f'{n}.npz')
            x=z['strength']
            a=z['axes']
            assert np.isfinite(a).all()
            keys=names if v=='v3' else list(old.config()['rules'])
            detail=dict(rate=dict(zip(keys,(abs(x)>.35).mean(0).tolist())),mean_z=float(a[:,2].mean()),
                mean_abs_pitch=float(abs(a[:,4]).mean()),sd_z=float(a[:,2].std()),
                yaw_fast=int((abs((np.diff(a[:,5])+180)%360-180)>30).sum()))
            if n=='wide':
                # Previously reviewed A126 / A125 / A128, exclusive end frames.
                detail['back_750_925']=int((abs((a[750:925,5]+180)%360-180)>90).sum())
                detail['premature_low_720_766']=int((x[720:766,3]>.35).sum())
                detail['low_775_960']=int((x[775:960,3]>.35).sum())
            if v=='v2':
                # Reweight only the Z contribution before clipping.
                weights=np.asarray([u['mix'][2] for u in old.config()['rules'].values()])
                assert np.max(abs(np.clip(x@weights,-1,1)-a[:,2]))<1e-5
                weights[3]=mix[3,2]
                detail['mean_z_low_weight_only']=float(np.clip(x@weights,-1,1).mean())
            res['real'][n][v]=detail
            print(n,v,round(detail['mean_z'],3),round(detail['mean_abs_pitch'],2),detail['yaw_fast'])
    (HERE/'metrics.json').write_text(json.dumps(res,indent=2,allow_nan=False))
if __name__=='__main__':run()
