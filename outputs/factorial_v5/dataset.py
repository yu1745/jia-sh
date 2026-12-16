from pathlib import Path
import numpy as np,json
H=Path(__file__).resolve().parent
O=H.parent; W=O.parent/'work';P=W/'factorial_v5';P.mkdir(exist_ok=True)
V=W/'semantic_v5'
lab=np.load(W/'semantic_v4/labels.npz')
N=int(lab['train_end']);D=int(lab['dev_end']);L=len(lab['ids'])
jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
recipes=[];vj=[];source=[];keys=[]
for i,k in enumerate(lab['source_rows']):
    c=jobs[k];idx=int(lab['idx'][i])
    if c['bank'] in ('full02','full04'):
        c=dict(c,actual=c['bank'][-2:],black=False,sleeve='0',pants='0')
    recipes.append(dict(c,wear=c.get('actual',c['wear']),seed=9800000+idx))
    vj.append(W/f'jepa/probe/vj{idx}.npy')
    source.append(int(k));keys.append('base')
for tag in ['extra','back','sides']:
    cs=json.loads((O/'semantic_v5'/('recipes.json' if tag=='extra' else f'{tag}.json')).read_text())
    z=np.load(V/f'{tag}.npz')
    for k in (np.load(V/'keep.npy') if tag=='extra' else range(len(cs))):
        assert cs[k]['id']==z['ids'][k]
        recipes.append(cs[k]);source.append(int(k));keys.append(tag)
n=len(recipes)
assert (N,D,L,n)==(1196,1238,1433,1964)
assert not {c['id'] for c in recipes[N:L]}&{c['id'] for c in recipes[:N]+recipes[L:]}
trainrows=np.r_[0:N,L:n]
assert len(trainrows)==1727
def rxpath(i):return P/'rx'/f'{i}.npy'
def vjread(i):
    if i<L:return np.load(vj[i])
    return np.load(V/f'{keys[i]}.npy',mmap_mode='r')[source[i]]

