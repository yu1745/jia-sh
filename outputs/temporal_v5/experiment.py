"""Paired temporal ablation. All training is delegated to the previous V-JEPA semantic recipe."""
from sampling import *
from paired import reference
from evaluate_factor import report,toaxes,wrap,quality,Net,train,read,truth,physical
from concurrent.futures import ThreadPoolExecutor
import argparse, gc

PAIRED=np.load(W/'motion_bridge/emokine.npz')
REAL,HEADING=reference(PAIRED)
MEAN=truth[:N,:,:32].mean((0,1),dtype=np.float64).astype('f')
STD=truth[:N,:,:32].std((0,1),dtype=np.float64).astype('f').clip(.02)
SCALE=np.array([1,1,1,48,85,180])
assert set(lab['names']) >= {'hip_twist','chest_twist','hip_side','level'}

def home(k):
    return BASE/'vj_sem' if k=='legacy' else ROOT/k

def features(k,idx=None):
    if k=='legacy':
        if idx is None:return torch.from_numpy(np.load(W/'semantic_v3/paired.npy'))
        return read('vj',np.asarray(idx))
    if idx is None:idx=[f'real{i}' for i in range(len(REAL))]
    x=torch.empty((len(idx),60,84,768),dtype=torch.float16)
    a=x.numpy()
    def load(pair):
        pos,i=pair
        a[pos]=np.load(CACHE/k/f'{i}.npy')
    with ThreadPoolExecutor(4) as pool:list(pool.map(load,enumerate(idx)))
    return x

def fit(k,pre_only=False):
    rows=np.r_[0:D,L:n]
    assert not set(rows)&set(range(D,L))
    x=None
    for phase,steps in [('pre',2125),('joint',1500)]:
        if pre_only and phase=='joint':break
        out=home(k)
        if (out/(phase+'.pt')).exists() and (out/(phase+'.json')).exists():
            if json.loads((out/(phase+'.json')).read_text())[-1]['step']==steps:continue
        if x is None:x=features(k,rows[:D] if pre_only else rows)
        train('vj','sem',x,phase=='joint',out=out)
    del x
    gc.collect();torch.cuda.empty_cache()

def load_model(k,stage='best'):
    net=Net('vj')
    net.load_state_dict(torch.load(home(k)/f'{stage}.pt',map_location='cpu',weights_only=True))
    return net.eval().cuda()

@torch.inference_mode()
def predict(net,x):
    preds=[net(v.cuda(),second=True)[:2] for v in x.split(16)]
    p,a=[torch.cat(items).cpu().numpy() for items in zip(*preds)]
    q=(p[:,:,:32]*STD+MEAN).clip(-1,1)
    hip=np.rad2deg(np.arctan2(p[:,:,36],p[:,:,37]))
    return q,toaxes(a),hip,a

def measure(pred,real):
    q,a,hip,_=pred
    if real:
        t,mask,h=REAL,PAIRED['valid'],HEADING
    else:
        t=truth[D:L]
        mask=np.ones(t.shape[:2],bool)
        h=np.rad2deg(np.arctan2(physical[D:L,:,5],physical[D:L,:,6]))
    assert t.shape[:2]==a.shape[:2] and np.isfinite(a).all() and np.isfinite(q).all()
    result=report(q,a,t,mask)
    result['hip_mae']=float(abs(wrap(hip-h))[mask].mean())
    result['combined']=float(np.mean(np.asarray(result['axes'])/SCALE))
    result['action_mae']=float(abs(q-t[:,:,:32])[mask].mean())
    return result

def info(k):
    log=json.loads((home(k)/'joint.json').read_text())
    assert len(log)==12 and log[-1]['step']==1500
    return min(log,key=lambda row:row['dev'][-1])

def row(r):
    return np.round([r['combined'],r['axes'][5],r['yaw_motion_turning'],r['flip_rate'],r['macro'],
                     r['actions']['hip_twist']['f1'] or 0,r['actions']['chest_twist']['f1'] or 0],5).tolist()

@torch.inference_mode()
def evaluate(k):
    chosen=info(k)
    net=load_model(k)
    dev=predict(net,features(k,np.arange(N,D)))[3]
    assert np.allclose(quality(torch.tensor(dev),torch.tensor(truth[N:D])).tolist(),chosen['dev'],atol=.025)
    result={'selected':chosen,'metrics':{}}
    arrays={}
    for phase in ('best','joint'):
        if phase=='joint':net=load_model(k,phase)
        for real in (False,True):
            source='paired' if real else 'synthetic'
            key=phase+'_'+source
            x=features(k,None if real else np.arange(D,L))
            pred=predict(net,x)
            r=measure(pred,real)
            if k=='legacy' and phase=='best':
                ref=(json.loads((BASE/'paired_results.json').read_text())['runs']['vj_sem'] if real else
                     json.loads((home(k)/'test.json').read_text())['test'])
                assert np.allclose(r['axes'],ref['axes'],atol=.01),(r['axes'],ref['axes'])
            arrays[key]=pred[1]
            arrays[key+'_actions']=pred[0]
            result['metrics'][key]=r
            print(k,key,row(r),flush=True)
            del x
    np.savez(CACHE/f'pred_{k}.npz',**arrays)
    (ROOT/f'metrics_{k}.json').write_text(json.dumps(result,indent=2,allow_nan=False))

def diagnostic():
    # Keep one readout fixed to measure feature shift separately from retraining.
    net=load_model('legacy')
    for domain,idx in [('synthetic',np.arange(D,L)),('paired',None)]:
        frozen(net,domain,idx)

def frozen(net,domain,idx):
    values={}
    for k in 'ABCD':
        pred=predict(net,features(k,idx))
        r=measure(pred,idx is None)
        values[k]=r
        print(domain,k,row(r),flush=True)
    dest='frozen_readout.json' if idx is None else 'frozen_synthetic.json'
    (ROOT/dest).write_text(json.dumps(values,indent=2,allow_nan=False))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','evaluate','diagnostic','run','pre'])
    parser.add_argument('keys',nargs='?',default='ABCD')
    args=parser.parse_args()
    if args.stage=='diagnostic':return diagnostic()
    for k in args.keys:
        assert k in 'ABCD'
        if args.stage=='pre':fit(k,pre_only=True)
        if args.stage in ('fit','run'):fit(k)
        if args.stage in ('evaluate','run'):evaluate(k)

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
