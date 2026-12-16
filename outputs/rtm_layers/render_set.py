"""Reproduce the existing camera convention and sample motion-disjoint windows."""
import json,sys,os,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
O=H.parent; W=O.parent/'work'; D=W/'sixh/motion'; P=W/'rtm_layers'
P.mkdir(exist_ok=True)
sys.path[:0]=[str(O),str(O/'training')]
import vmd6 as v
from rtm_probe import forward_bend
def cam(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def truth(src,a):
    raw=Path(src['file']).read_bytes()
    keys=np.frombuffer(raw,dtype='S15,V96',count=int.from_bytes(raw[50:54],'little'),offset=54)['f0']
    names={k.split(b'\0')[0] for k in set(keys.tolist())}
    high=any(q.encode('cp932') in names for q in (v.HIGH,v.CHEST))
    alpha=.6 if high and v.LOW.encode('cp932') in names else float(high)
    q=v.mix(v.unit(a[:,13:17]),v.unit(v.mul(a[:,17:21],a[:,21:25])),alpha)
    return Rotation.from_quat(q).as_matrix()
def plan():
    rng=np.random.default_rng(952)
    cfg=json.loads((O/'portrait_gpu/jobs.json').read_text())
    split={s['id']:s for s in json.loads((O/'lexicon/split.json').read_text())}
    jobs=[];labels=[];idx=[];sources=json.loads((O/'sixh/sources.json').read_text())
    for src in sources:
        k=src['id']
        if k not in split:continue
        role=split[k]['role'];assert role==src['role']
        options={'train':cfg[48:],'dev':cfg[:24],'test':cfg[24:48]}[role]
        a=np.fromfile(D/f'{k}.raw','f').reshape(-1,87)
        j=np.fromfile(D/f'{k}.bin','f').reshape(-1,17,3)
        assert len(a)==len(j)
        if len(a)<100:continue
        lean=forward_bend(j)
        r=truth(src,a)
        centres=np.arange(50,len(a)-49,6)
        delta=np.linalg.norm(np.diff(a[:,10:13],axis=0),axis=-1)
        valid=np.convolve((delta>1.4).astype('i'),np.ones(99),'valid')==0
        centres=centres[valid[centres-50]]
        if not len(centres):continue
        bends=centres[(lean[centres]>=32)&(lean[centres]<=100)]
        for kind in ['natural']+(['side'] if role!='train' or rng.random()<.54 else [])+(['bend'] if len(bends) else [])+(['bend_side'] if len(bends) and (role!='train' or max(lean[bends])>=50) else []):
            cand=centres.copy() if not kind.startswith('bend') else bends.copy()
            rng.shuffle(cand)
            if kind.startswith('bend'):cand=cand[np.argsort(-lean[cand]+rng.uniform(-7,7,len(cand)))]
            for mid in cand[:16]:
                start=int(mid-50);sl=slice(start,start+100)
                if a[sl,37:40].std(0).max()<.01 and np.ptp(j[sl,5:7],axis=0).max()<.025:continue
                if kind.endswith('side'):
                    theta=rng.choice([-1,1])*rng.uniform(1.25,1.88)-np.arctan2(r[mid,0,2],r[mid,2,2])
                else:theta=rng.uniform(-.45,.45)
                C=cam(theta)
                offset=j[sl,11:13].mean((0,1));offset[1]=0
                u=(j[sl]-offset)@C.T
                d=rng.uniform(3.2,4.7);z=u[:,:,2]+d
                if z.min()<1:continue
                x=(u[:,:,0].min()+u[:,:,0].max())*.5
                h=rng.uniform(.85,1.03)
                span=max(2.12,2.22*d*((abs(u[:,:,0]-x)+.18)/z).max()*16/9,2.22*d*((abs(u[:,:,1]-h)+.18)/z).max())
                if span>5.3:continue
                c=options[rng.integers(len(options))].copy()
                c.update(id=k,role=role,kind=kind,start=start,theta=float(theta),delta=offset.tolist(),offset=float(x),height=h,aim=h,distance=d,span=float(span),
                         fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),bgseed=c['seed'],seed=17100000+len(jobs))
                jobs.append(c)
                t=np.arange(start,start+100,4)
                p=(a[t,10:13]-a[start,10:13])@C.T*.105
                labels.append(np.c_[p,(C@r[t]).reshape(-1,9),lean[t]])
                idx.append(split[k]['hash'])
                break
    for role in ('train','dev','test'):
        assert not {h for h,c in zip(idx,jobs) if c['role']==role}&{h for h,c in zip(idx,jobs) if c['role']!=role}
        print(role,len(set(c['id'] for c in jobs if c['role']==role)),sum(c['role']==role for c in jobs),flush=True)
    (H/'jobs.json').write_text(json.dumps(jobs))
    np.save(P/'truth.npy',np.array(labels,dtype=np.float32))
    return jobs
if __name__=='__main__':
    jobs=plan()
    sys.path.insert(0,str(O/'sixh'))
    import render as r
    out=P/'frames';out.mkdir(exist_ok=True)
    start=time.time()
    todo=[i for i in range(len(jobs)) if not (out/f'{i}.npy').exists()]
    def store(i,x):
        if x is None:return
        dst=out/f'{todo[i]}.npy'
        np.save(out/'next.npy',x[:,:,2:-2,:3].copy())
        os.replace(out/'next.npy',dst)
    if todo:print(r.stream.render([jobs[i] for i in todo],store,2),flush=True)
    print('kept',len(list(out.glob('[0-9]*.npy'))),time.time()-start)
