"""Native indoor RGB to V5 C40 cache. Unchanged real footage reuses frozen features."""
from run import HERE,LOG,PROJECT,sys,time,json
from sampling import P,W,CACHE,recipes,plan,n,N,D,L,np,torch,Encoder
import hashlib,shutil
import reproduce
NATIVE=HERE.parent/'native'
sys.path.insert(0,str(NATIVE))
from native_gl import render
from rooms import setting
DEST=LOG/'C'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def complete(i):
    path=DEST/f'{i}.npy'
    return path.exists() and path.stat().st_size==128+60*84*768*2
def manifest():
    base=json.loads((CACHE/'manifest.json').read_text())
    source=[NATIVE/f for f in ('native_gl.py','contact.py','rooms.py','rig.py','room.frag','room.vert','surface.frag','surface.vert','composite.frag','pack.comp')]
    source.extend([HERE.parent/'video_encoder.py',PROJECT/'checkpoint/reproduce.py'])
    assert base['layout']['C']==plan('C').tolist()
    assert base['recipes']==hashlib.sha256(json.dumps(recipes,sort_keys=True).encode()).hexdigest()
    assert base['encoder']==digest(PROJECT/'outputs/jepa/hi/best.pt')
    info=dict(layout='C40',recipes=base['recipes'],tail=base['encoder'],encoder=digest(W/'jepa/model.safetensors'),
              rooms=[list(setting(c)) for c in recipes],renderer='indoor01',targets=digest(P/'targets.npz'),
              source={f.name:digest(f) for f in source})
    path=LOG/'manifest.json'
    if path.exists():assert info==json.loads(path.read_text()),'cache mismatch'
    else:path.write_text(json.dumps(info,indent=2))
@torch.inference_mode()
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    manifest()
    pending=[i for i in [*range(N),*range(L,n),*range(N,D),*range(D,L)] if not complete(i)]
    if not pending:return
    assert shutil.disk_usage(LOG).free>len(pending)*7741568+2**30
    engine=Encoder('C',reproduce.core())
    ref=np.load(CACHE/'C/0.npy')
    probe=engine.run(np.load(P/'check0.npy'))[0]
    cos=float(torch.nn.functional.cosine_similarity(torch.from_numpy(probe).float(),torch.from_numpy(ref).float(),dim=-1).mean())
    print('Original C40 probe cosine',cos,'exact',np.array_equal(ref,probe),flush=True)
    assert cos>.9999
    start=time.monotonic()
    def store(i,x):
        assert x.shape==(240,384,224,3) and np.all(x[::20,:,:4]==127) and x[::20,:,4:-4].std()>5
        a=engine.run(x)[0]
        assert a.shape==(60,84,768) and a.dtype==np.float16 and np.isfinite(a).all()
        file=DEST/f'{i}.npy'
        tmp=file.with_suffix('.partial.npy')
        np.save(tmp,a);tmp.replace(file)
        store.count+=1
        j=store.count
        if j in (1,3,5,len(pending)) or j%10==0:
            dt=time.monotonic()-start
            data=dict(done=n-len(pending)+j,total=n,new=j,seconds=round(dt,2),remaining_s=round(dt/j*(len(pending)-j)),row=i)
            (LOG/'progress.json').write_text(json.dumps(data))
            print(time.strftime('%H:%M:%S'),data,flush=True)
    store.count=0
    render(pending,recipes,store)
    assert all(complete(i) for i in range(n))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
