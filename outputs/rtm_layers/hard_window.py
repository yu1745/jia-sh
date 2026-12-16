"""Drop-in candidate: change only the rotation weights of the previous large-window pipeline."""
from large_window import Window as Original
from hard_eval import restore,L,json,SEEDS
from knee_window import cuts,P,B,jobs,np

class Window(Original):
    def __init__(self,ensemble=False):
        super().__init__(ensemble)
        for key in self.heads['orientation']:
            if key not in self.heads['xy']:self.nets.pop(key)
        seeds=SEEDS if ensemble else [json.loads((L/'selection.json').read_text())['seed']]
        self.heads['orientation']=[]
        for s in seeds:
            key=('hard',s,False)
            self.nets[key]=restore('hard',s)
            self.heads['orientation'].append(key)

if __name__=='__main__':
    i=next(v['i'] for v in cuts() if v['role']=='test')
    j=next(k for k,c in enumerate(jobs) if c['role']=='test' and c['kind']=='bend_side')
    for avg in [False,True]:
        win=Window(avg);before=Original(avg)
        for folder,k in [(P/'full',i),(B,i),(P/'full',j)]:
            with np.load(folder/f'{k}.npz') as f:
                h=int(f['height']) if 'height' in f else 192
                args=f['z'],f['crops'],f['score'],f['D'],108,192
            xyz,rot,ok=win(*args,fov=jobs[k]['fov'],bottom=h)
            old,oldr,oldok=before(*args,fov=jobs[k]['fov'],bottom=h)
            assert np.array_equal(ok,oldok) and np.allclose(old,xyz,atol=1e-6) and np.allclose(xyz[0],0)
            assert not np.allclose(rot,oldr)
            assert np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=2e-5) and np.allclose(np.linalg.det(rot),1,atol=2e-5)
            print('ensemble',avg,'index',k,'height',h,'valid',ok.sum(),'max xyz change',abs(old-xyz).max())
