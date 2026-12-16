"""One render per example, three new feature layouts, resuming only complete rows."""
from sampling import *
import inspect, os
sys.path.insert(0,str(ROOT.parent/'pure'))
import render8 as r

def path(i,k):
    return CACHE/k/f'{i}.npy'
def convert(buf):
    pixels=np.frombuffer(buf,np.uint8).reshape(4608,4320,4)[::-1,:,:3]
    x=pixels.reshape(12,384,20,216,3).transpose(0,2,1,3,4)
    return np.pad(x.reshape(240,384,216,3),((0,0),(0,0),(4,4),(0,0)),constant_values=127)
def manifest():
    for k in 'ABCD':(CACHE/k).mkdir(exist_ok=True)
    data=np.load(W/'motion_bridge/emokine.npz')
    files=sorted((W/'motion_bridge/clips').glob('*.npy'))
    assert np.array_equal(data['keys'],[f.stem for f in files])
    sha=lambda a:hashlib.sha256(a).hexdigest()
    d=dict(layout={k:plan(k).tolist() for k in 'ABCD'},recipes=sha(json.dumps(recipes,sort_keys=True).encode()),
        real=[f.stem for f in files],encoder=sha((ROOT.parent/'jepa/hi/best.pt').read_bytes()),
        page=sha((W/'spatial26b/hi.html').read_bytes()))
    assert d['recipes']==(P/'manifest.sha256').read_text()
    m=CACHE/'manifest.json'
    if m.exists():assert d==json.loads(m.read_text())
    else:m.write_text(json.dumps(d,indent=2))
    return files

def complete(i):
    return all(path(i,k).exists() and path(i,k).stat().st_size==60*84*768*2+128 for k in 'ABCD')
@torch.inference_mode()
def run():
    files=manifest()
    order=list(range(D,L))+list(range(N,D))+list(range(N))+list(range(L,n))+[f'real{i}' for i in range(len(files))]
    todo=[i for i in order if not complete(i)]
    start=time.time()
    if not todo:return
    engine=Encoder('ABCD')
    saved=0
    check=[0,N,D,D+65,D+130,L,L+299,L+379]
    def store(i,x):
        nonlocal saved
        v=engine.run(x)
        assert v.shape==(4,60,84,768) and np.isfinite(v).all()
        if i in check:
            ref=np.load(P/f'check{i}.npy')
            mismatch=float(np.mean(x!=ref))
            cached=torch.from_numpy(vjread(i)).view_as(torch.from_numpy(v[0])).float()
            cosine=float(torch.nn.functional.cosine_similarity(cached,torch.from_numpy(v[0]).float(),dim=-1).mean())
            print('match',i,mismatch,cosine,flush=True)
            assert cosine>.999,(i,mismatch,cosine)
            (CACHE/f'match_{i}.json').write_text(json.dumps(dict(row=i,mismatch=mismatch,cosine=cosine)))
        for k,a in zip('BCDA',v[[1,2,3,0]]):
            f=path(i,k)
            tmp=f.with_suffix('.partial.npy')
            np.save(tmp,a);tmp.replace(f)
        assert complete(i)
        saved+=1
        if saved%10==0 or saved in (1,3,5,len(todo)):
            stats=dict(done=len(order)-len(todo)+saved,total=len(order),row=i,new=saved,seconds=round(time.time()-start,1))
            (CACHE/'progress.json').write_text(json.dumps(stats))
            print(stats,flush=True)
    home=CACHE/'render';home.mkdir(exist_ok=True)
    env=dict(r.env,build=lambda mode:None,convert=convert,P=home)
    script=inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=180')
    exec(script,env)
    syn=[i for i in todo if isinstance(i,int)]
    if syn:
        print(env['render']([recipes[i] for i in syn],lambda k,x:store(syn[k],x),1))
    for i in todo:
        if isinstance(i,str):store(i,np.load(files[int(i[4:])]))
    assert all(complete(i) for i in order)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):run()
