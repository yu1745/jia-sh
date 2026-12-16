"""Paired C40 encoder comparison with the same S action model and held-out groups."""
from fit_visual import HERE,ROOT,SAVE,model,adapter,projected,torch,np,json,D,L,N,sys
# The legacy training scripts also add semantic_v3/compare.py to sys.path.
sys.path.insert(0,str(HERE.parent/'scale'))
from compare import aggregate,diagnose
from experiment import truth,lab,REAL,PAIRED

def trace(k):
    curves={}
    for phase in ('pre','final'):
        data=json.loads((ROOT/f'{k}_pure_{phase}.json').read_text())
        assert data[-1]['step']==(2125 if phase=='pre' else 1500)
        curves[phase]=[dict(step=r['step'],train=r['loss'][1],dev=r['dev']) for r in data]
    return curves

@torch.inference_mode()
def run():
    report={}
    for k in 'BL':
        p=adapter(k)
        report[k]=dict(params=sum(v.numel() for v in model(k).parameters()),
            channels=len(p['center']),samples=p['samples'],variance=p['energy'],trace=trace(k))
        for phase in ('pre','final'):report[k][phase]={}
    for domain,idx in [('dev',np.arange(N,D)),('synthetic',np.arange(D,L)),('paired',None)]:
        if idx is None:
            y,mask,ids=REAL[:,:,:32],PAIRED['valid'],PAIRED['seq']
            idx=[f'real{i}' for i in range(len(y))]
        else:
            y=truth[idx,:,:32];mask=np.ones(y.shape[:2],bool);ids=lab['ids'][idx]
        baseline={};reference={}
        for k in 'BL':
            x=projected(k,idx)
            for phase in ('pre','final'):
                net=model(k,phase).cuda().eval()
                q=torch.cat([net(b.cuda()) for b in x.split(16)]).cpu().numpy()
                assert np.isfinite(q).all() and q.shape==y.shape
                r=report[k][phase]
                if domain=='dev':
                    grid=[(diagnose(q[mask],y[mask],i/100)['macro'],i/100) for i in range(10,61)]
                    r.update(threshold=max(grid)[1],dev_macro=diagnose(q[mask],y[mask],.35)['macro'])
                    continue
                if k=='B':baseline[phase]=q
                draws,summary=aggregate(q.astype(float),y,mask,ids,baseline[phase],r['threshold'])
                if k=='B':reference[phase]=draws
                else:
                    diff={}
                    for metric,v in draws.items():
                        d=v-reference[phase][metric]
                        diff[metric]=[float(d[0]),*np.nanpercentile(d[1:],[2.5,97.5]).tolist()]
                    summary['difference_to_B']=diff
                r[domain]=summary
                print(k,phase,domain,summary['macro'],summary['signed_ap'],summary['mae'],flush=True)
                np.save(ROOT/f'{k}_{phase}_{domain}.npy',q)
            del x
    (HERE/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),newline='\n')

if __name__=='__main__':run()
