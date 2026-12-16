"""Paired effects at the dance level. Preserve all three test appearances together."""
from dataset import *
def wrap(x):return (x+180)%360-180
tags=['vj_geo','vj_sem','rx_geo','rx_sem']
effects={'semantic_vj':[-1,1,0,0],'semantic_rx':[0,0,-1,1],
         'semantic_mean':[-.5,.5,-.5,.5],'rx_minus_vj':[-.5,-.5,.5,.5],
         'interaction':[1,-1,-1,1]}
def compare():
    t=np.load(P/'targets.npz')['truth'][D:L,:,-6:].astype('d')
    ids=lab['ids'][D:L]
    unique,idx,num=np.unique(ids,return_counts=True,return_inverse=True)
    assert len(unique)==65 and (num==3).all()
    group=np.eye(len(unique))[idx].T
    rng=np.random.default_rng(1303)
    weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=5000)
    dy=lambda a:wrap(a[:,30:,-1]-a[:,:-30,-1])
    turning=abs(dy(t))>=35
    result=dict(dances=len(unique),windows=len(t),turn_pairs=int(turning.sum()),runs={},effects={})
    values={}
    def add(key,err,mask=None):
        total=group@err.sum(1)
        count=group@(np.ones(err.shape) if mask is None else mask).sum(1)
        den=weights@count
        values.setdefault(key,[]).append((total.sum()/count.sum(),(weights@total)/np.where(den>0,den,np.nan)))
    for tag in tags:
        run=H/tag
        data=np.load(run/'prediction.npz')
        assert np.array_equal(data['ids'],ids)
        report=json.loads((run/'test.json').read_text())
        metrics=report['test']
        result['runs'][tag]=dict(step=report['best_step'],mae=metrics['axes'],turn=metrics['yaw_motion_turning'],
            combined=metrics['common_mae'],macro_f1=metrics['macro'],pre_f1=report['pre_probe']['macro'],
            final=report['fixed_step_axes'],pre_hip=report['pre_hip_heading'],best_hip=report['best_hip_heading'])
        for key in ['axes','final','pre_probe']:
            a=data[key].astype('d')
            e=abs(a-t);e[:,:,5]=abs(wrap(a[:,:,5]-t[:,:,5]))
            if key=='axes':
                assert np.allclose(e.mean((0,1)),metrics['axes'],atol=.001)
            for k,axis in enumerate(['x','y','z','roll','pitch','yaw']):
                add(key+'/'+axis,e[:,:,k])
            add(key+'/combined',(e/[1,1,1,48,85,180]).mean(2))
            add(key+'/shift',e[:,:,:3].mean(2))
            add(key+'/turn',abs(wrap(dy(a)-dy(t)))*turning,turning)
    for k,rows in values.items():
        avg,boot=zip(*rows)
        stats={}
        for name,c in effects.items():
            v=np.array(c)
            stats[name]=[float(v@avg),*np.nanpercentile(v@np.array(boot),[2.5,97.5]).tolist()]
        result['effects'][k]=stats
    (H/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for k,row in result['runs'].items():print(k,row)
    for key in ('axes/combined','axes/shift','axes/yaw','axes/turn','final/combined'):
        print(key,{k:np.round(v,5).tolist() for k,v in result['effects'][key].items()})
if __name__=='__main__':compare()
