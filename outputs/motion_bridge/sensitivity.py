"""Descriptive timing sensitivity. Keep student weights and predictions identical across timing hypotheses."""
from folds import *
from align import get
import zipfile
@torch.inference_mode()
def run():
    j,xy,c,v,src,good,seq,keys=paired()
    q=frozen('teacher.pt')
    sync=json.loads((HERE/'sync.json').read_text())
    gt={}
    with zipfile.ZipFile(P/'verified.zip') as archive:
        for delta in [0,-.1,.1,-.2,.2,None]:
            poses=[];valid=[]
            for record,k in zip(sync,keys):
                assert record['key']==k
                m=get(archive,k)
                secs=np.arange(240)/30+(record['video_s']-8)/2
                t=secs+(record['offset_s']+delta if delta is not None else 0)
                frames=np.rint(t*240).astype(int)
                valid.append((frames>=0)&(frames<len(m)))
                poses.append(m[frames.clip(0,len(m)-1)])
            gt[str(delta)]=(directions(torch.tensor(np.stack(poses),device=D,dtype=torch.float32)),torch.tensor(np.stack(valid),device=D))
    common=src
    for d,valid in gt.values():common=common&valid
    assert common.sum(1).min()>15
    x=torch.tensor(np.load(P/'paired_rgb.npz')['rgb'],device=D)
    out={}
    def stats(y):
        result={}
        for name,(d,_) in gt.items():
            ang=angles(y,d)
            result[name]=np.array([float(ang[seq==i][common[seq==i]].mean()) for i in range(1,10)])
        return result
    pose=load2('robust.pt')(inputs2(xy,c))
    out['pose']=[stats(q.decode(pose))]
    out['motionless']=[]
    for f in range(3):
        # Constant predictor from six training choreographies. No evaluation-frame averaging.
        fold=(seq-1)%3
        d,valid=gt['0']
        mean=d[fold!=f][(v&valid)[fold!=f]].mean(0)
        if f==0:y=mean.repeat(len(j),240,1,1)
        y[fold==f]=mean
    out['motionless'].append(stats(y))
    for mode in ('synth','pseudo','relative','few','hybrid','sensor'):
        out[mode]=[]
        for seed in [125,515,918]:
            pred=torch.zeros_like(j[:,:,:11])
            for f in range(3):
                name=('' if mode=='synth' else f'fold{f}_')+f'rgb_{mode}_{seed}'
                pred[fold==f]=q.decode(load_rgb(name)(x[fold==f]))
            out[mode].append(stats(pred))
    result=dict(common_n=int(common.sum()),summary={})
    for k,rows in out.items():
        result['summary'][k]={key:round(float(np.mean([r[key] for r in rows])),4) for key in gt}
        print(k,result['summary'][k])
    (HERE/'timing_sensitivity.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
