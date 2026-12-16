"""Apply the shared V4 rules to the new V5 training windows, preserving actual pre/post roll."""
import json,subprocess
from pathlib import Path
import numpy as np
from rules import screen
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
Q=W/'v4_data_audit';Q.mkdir(exist_ok=True)
rig=H.parent/'motion/rig.cjs'
def recover(recipes,visible):
    joints=np.empty((len(recipes),420,6,3),'f')
    for wear in sorted(set(c['wear'] for c in recipes)):
        indices=[i for i,c in enumerate(recipes) if c['wear']==wear]
        for lo in range(0,len(indices),45):
            clips=[]
            for i in indices[lo:lo+45]:
                c=recipes[i];f=c['start']
                raw=np.memmap(W/f"sixh/motion/{c['id']}.raw",'f','r').reshape(-1,87)
                begin=max(f-90,0);a=raw[begin:f+330].copy()
                for k in (10,53,80):a[:,k:k+3]-=np.array(c['delta'])/.105
                clips.append((i,a,f-begin))
            buf=np.concatenate([a for _,a,_ in clips]).tobytes()
            proc=subprocess.run(['node',str(rig),'--stdio',wear],input=buf,stdout=subprocess.PIPE,check=True)
            generated=np.frombuffer(proc.stdout,'<f4').reshape(-1,17,3)
            for i,a,off in clips:
                j=generated[:len(a)].copy();j[:,:,2]*=-1
                generated=generated[len(a):]
                assert np.allclose(j[off:off+240],visible[i],atol=1e-6,rtol=0),i
                joints[i]=np.pad(j[:,[5,6,11,12,15,16]],((90-off,330+off-len(j)),(0,0),(0,0)),mode='edge')
            assert len(generated)==0
    return joints
def run():
    ex=np.load(W/'semantic_v5/extra.npz')
    recipes=json.loads((H.parent/'semantic_v5/recipes.json').read_text())
    base=np.load(W/'semantic_v4/labels.npz')
    old=json.loads((W/'semantic_proto/jobs.json').read_text())[:1764]
    m=ex['ids'];y=ex['labels'];n=len(m);idx=np.arange(n)
    assert n==320 and np.array_equal(idx,[c['index'] for c in recipes])
    assert np.array_equal(m,[c['id'] for c in recipes])
    assert not set(m)&set(base['ids'][int(base['train_end']):])
    assert len(set(m))==n
    for i,c in enumerate(recipes):
        assert all(abs(o['start']-c['start'])>=240 for o in old if o['id']==c['id'])
        assert np.array_equal((abs(y[i][:,[13,7]])>=.35).sum(0),c['count'])
    j=recover(recipes,ex['j'])
    weights,report=screen(j,y,m,idx,idx,base['names'],recipes,H,Q,prefix='extra_')
    assert weights.shape==(320,240,32)
    print(report['channels']['hip_twist'],report['channels']['chest_twist'])
if __name__=='__main__':run()
