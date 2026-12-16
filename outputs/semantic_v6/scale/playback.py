"""Cache the five full clips once and read all pure-action scales on identical pixels."""
from sweep import HERE,LOG,build,CONFIG,np,torch,sys,json
sys.path.insert(0,str(HERE.parent))
from predict_video import VIDEOS,OUT,process,merge,load

@torch.inference_mode()
def encode():
    runtime=load()
    for key,(source,n,filters) in VIDEOS.items():
        dest=LOG/key
        cache=LOG/(key+'.npy')
        if cache.exists():continue
        capture=[]
        process(runtime,source,filters,n,dest,capture=capture)
        a=np.load(OUT/(key+'.npz'))
        b=np.load(dest.with_suffix('.npz'))
        np.testing.assert_array_equal(a['starts'],b['starts'])
        np.testing.assert_allclose(a['strength'],b['strength'],atol=.001,rtol=0)
        x=torch.cat(capture).numpy()
        assert len(x)==len(a['starts'])
        tmp=cache.with_suffix('.partial.npy')
        np.save(tmp,x)
        tmp.replace(cache)
        del x,capture
        print('cached',key,flush=True)

@torch.inference_mode()
def predict():
    nets={size:build(size,'final').cuda().eval() for size in CONFIG}
    report={}
    for key,(_,n,_) in VIDEOS.items():
        x=torch.from_numpy(np.load(LOG/(key+'.npy'),mmap_mode='c'))
        a=np.load(OUT/(key+'.npz'))
        ref=np.load(OUT/(key+'_controls.npz'))
        data={};report[key]={}
        for size,net in nets.items():
            q=torch.cat([net(b.cuda()) for b in x.split(16)]).cpu().numpy()
            v=merge(q,np.zeros((*q.shape[:2],2)),a['starts'],n)[0]
            assert v.shape==(n,32) and np.isfinite(v).all()
            if size=='S':np.testing.assert_allclose(v,ref['pure'],atol=.001,rtol=0)
            data[size]=v
            z=abs(v[:,13])
            metrics=dict(peak=float(z.max()),mean=float(z.mean()),active_frames=int((z>=.35).sum()))
            if key=='hip':metrics['regions']=[float(z[l:r].mean()) for l,r in [(90,330),(330,495),(570,810)]]
            report[key][size]=metrics
        np.savez(LOG/(key+'_scaled.npz'),names=a['names'],**data)
        print(key,report[key],flush=True)
    (HERE/'playback.json').write_text(json.dumps(report,indent=2,allow_nan=False),newline='\n')

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        if '--cache' in sys.argv:encode()
        else:predict()
