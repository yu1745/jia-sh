"""GPU WebGL renders. Check the sampled path against the previously saved frame cache."""
from hard_plan import B,L,P,H,O,np,time,json,sys,os
sys.path.insert(0,str(O/'sixh'))
import render
def start(B=B,L=L):
    ref=json.loads((H/'jobs.json').read_text())[:8]
    diffs=[]
    def check(i,a):
        assert a is not None
        b=np.load(P/f'frames/{i}.npy')
        diffs.append(float(abs(a.astype('f')-b).mean()))
    render.stream.render(ref,check,2,sample25=True)
    print('reference MAE RGB 0-255',diffs,flush=True)
    assert max(diffs)<1
    jobs=json.loads((L/'plan.json').read_text())
    root=B/'rgb'
    todo=[i for i in range(len(jobs)) if not (root/f'{i}.npy').exists() and not (root/f'{i}.skip').exists()]
    def store(j,x):
        i=todo[j]
        if x is None:
            (root/f'{i}.skip').touch()
        else:
            assert x.shape==(25,192,108,3)
            np.save(root/'pending.npy',x)
            os.replace(root/'pending.npy',root/f'{i}.npy')
    if todo:print(render.stream.render([jobs[i] for i in todo],store,2,sample25=True),flush=True)
    print('kept',len(list(root.glob('[0-9]*.npy'))),'border rejects',len(list(root.glob('*.skip'))))
if __name__=='__main__':start()
