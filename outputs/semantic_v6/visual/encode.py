"""Paired ViT-B and ViT-L on exactly the same C40 RGB buffers. No project tuning."""
from fetch import HERE,PROJECT,ROOT,FILE,digest,SHA
import sys,json,time,hashlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(HERE.parents[1]/'temporal_v5'))
from sampling import recipes,N,D,L,n,P,W,torch,np,Encoder
sys.path.insert(0,str(HERE.parents[1]/'temporal_v5/native'))
from native_gl import render as produce
from rooms import setting
from fast_rope import optimize
sys.path.insert(0,str(HERE.parents[1]/'jepa/upstream'))
from app.vjepa_2_1.models.vision_transformer import vit_base,vit_large
from safetensors.torch import load_file
BASE=W/'jepa/model.safetensors'
B_SHA='e89509a1d64dbd117b17d5c32a1d0b1892d3698d75249e4a001cb490ca7e4017'
DIMS={'B':768,'L':1024}
def backbone(key):
    path,sha,make=(BASE,B_SHA,vit_base) if key=='B' else (FILE,SHA,vit_large)
    assert digest(path)==sha
    core=make(patch_size=16,img_size=(384,384),num_frames=64,tubelet_size=2,use_sdpa=True,
              use_SiLU=False,wide_SiLU=True,uniform_power=False,use_rope=True,img_temporal_dim_size=1,
              interpolate_rope=True,handle_nonsquare_inputs=True)
    core.load_state_dict(load_file(str(path)),strict=True,assign=True)
    print(key,'parameters',sum(p.numel() for p in core.parameters()),flush=True)
    return core.requires_grad_(False).eval().bfloat16().cuda()

def path(k,i):return ROOT/k/f'{i}.npy'
def exists(k,i):
    p=path(k,i)
    return p.exists() and p.stat().st_size==128+60*84*DIMS[k]*2

def order():
    rng=np.random.default_rng(1303)
    train=rng.permutation(N).tolist()
    extra=rng.permutation(np.arange(L,n)).tolist()
    return train[:120]+extra[:53]+list(range(N,D))+list(range(D,D+65))+[f'real{i}' for i in range(63)]+train[120:]+extra[53:]+list(range(D+65,L))

def manifest():
    files=sorted((W/'motion_bridge/clips').glob('*.npy'))
    real=np.load(W/'motion_bridge/emokine.npz')
    assert np.array_equal(real['keys'],[f.stem for f in files])
    sha=hashlib.sha256(json.dumps(recipes,sort_keys=True).encode()).hexdigest()
    assert sha==(P/'manifest.sha256').read_text()
    native=HERE.parents[1]/'temporal_v5/native'
    code=[native/x for x in ('rig.py','native_gl.py','surface.vert','surface.frag','pack.comp',
                             'rooms.py','contact.py','room.vert','room.frag','composite.frag')]
    code.extend([HERE/'fast_rope.py',HERE.parent.parent/'temporal_v5/video_encoder.py'])
    info=dict(recipes=sha,real=[f.stem for f in files],weights=[B_SHA,SHA],
              layout='C40',renderer='indoor01',rooms=[list(setting(c)) for c in recipes],
              source={f.name:digest(f) for f in code})
    dst=ROOT/'manifest.json'
    if dst.exists():assert info==json.loads(dst.read_text()),'Do not mix different feature sources'
    else:dst.write_text(json.dumps(info,indent=2))
    return files

def save(i,values):
    for k,y in values.items():
        assert y.shape==(60,84,DIMS[k]) and np.isfinite(y).all()
        dst=path(k,i)
        tmp=dst.with_suffix('.partial.npy')
        np.save(tmp,y);tmp.replace(dst)

@torch.inference_mode()
def run():
    files=manifest()
    assert len(files)==63
    keys='BL'
    for k in keys:(ROOT/k).mkdir(exist_ok=True)
    rows=order()
    assert len(rows)==len(set(rows))==n+len(files)
    pending=[i for i in rows if not all(exists(k,i) for k in keys)]
    if not pending:return
    engines={k:Encoder('C',optimize(backbone(k))) for k in keys}
    torch.cuda.synchronize()
    start=time.time()
    saved=0
    last=None
    def confirm():
        nonlocal saved,last
        if last is None:return
        i,future=last
        future.result()
        last=None
        saved+=1
        if saved%10==0 or saved in (1,3,len(pending)):
            info=dict(done=len(rows)-len(pending)+saved,new=saved,total=len(rows),seconds=round(time.time()-start,1),row=i)
            (ROOT/'progress.json').write_text(json.dumps(info))
            print(info,flush=True)
    with ThreadPoolExecutor(1) as pool:
        def store(i,x):
            nonlocal last
            # The V5 check*.npy files have curtain backgrounds. Only compare like-for-like.
            if isinstance(i,int):
                assert x.shape==(240,384,224,3) and x.dtype==np.uint8
                assert x[::20,:,4:-4].std()>5 and np.all(x[::20,:,:4]==127)
                if (P/f'check{i}.npy').exists():
                    check=ROOT/f'check{i}.npy'
                    if check.exists():
                        mae=float(abs(x[::5].astype('i2')-np.load(check)).mean())
                        assert mae<3.,(i,mae)
                    else:np.save(check,x[::5])
            ys={key:engines[key].run(x)[0] for key in keys if not exists(key,i)}
            confirm()
            last=i,pool.submit(save,i,ys)
        produce([i for i in pending if isinstance(i,int)],recipes,store)
        for i in pending:
            if isinstance(i,str):store(i,np.load(files[int(i[4:])]))
        confirm()
    assert all(exists(k,i) for k in keys for i in rows)

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):run()
