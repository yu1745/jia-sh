"""One additional real-VMD RGB render per row. Same tuned ViT-B/16 as indoor baseline."""
from corpus import *
import time,shutil
sys.path.insert(0,str(HERE.parent))
from sampling import Encoder,torch
import reproduce
from native_gl import render

def load_motion(c):
    return frames(c)[0]

def crop(a,c):
    if 'bottom' not in c:return a
    # Fixed view of the top of the original frame. Keep the full width and letterbox
    # the missing area, matching the real portrait input convention.
    b=c['bottom']
    result=np.full_like(a,127)
    result[:,:b]=a[:,:b]
    return result

def complete(i):
    path=LOG/'features'/f'{i}.npy'
    return path.exists() and path.stat().st_size==128+60*84*768*2
@torch.inference_mode()
def run(count):
    rows=json.loads((LOG/'plan.json').read_text())
    assert 0<count<=len(rows)
    baseline=json.loads((BASE/'manifest.json').read_text())
    assert baseline['tail']==digest(O/'jepa/hi/best.pt')
    sources=[HERE.parent/'native'/f for f in baseline['source'] if f not in ('reproduce.py','video_encoder.py')]
    sources+=[HERE/'corpus.py',HERE/'encode_more.py',HERE.parent/'video_encoder.py',PROJECT/'checkpoint/reproduce.py']
    manifest=dict(encoder=baseline['encoder'],tail=baseline['tail'],layout='C40',plan=digest(LOG/'plan.json'),
                  code={p.name:digest(p) for p in sources})
    config=LOG/'visual_manifest.json'
    if config.exists():assert manifest==json.loads(config.read_text())
    else:dump(config,manifest)
    todo=[i for i in range(count) if not complete(i)]
    if not todo:return
    assert shutil.disk_usage(LOG).free>len(todo)*7741568+3*2**30
    engine=Encoder('C',reproduce.core())
    probe=engine.run(np.load(P/'check0.npy'))[0]
    ref=np.load(PROJECT/'cache/runs/temporal_v5/C/0.npy')
    assert float(torch.nn.functional.cosine_similarity(torch.from_numpy(probe).float(),torch.from_numpy(ref).float(),dim=-1).mean())>.9999
    start=time.monotonic()
    def store(i,x):
        assert x.shape==(240,384,224,3) and np.isfinite(x).all() and x[::20,:,4:-4].std()>5
        a=engine.run(crop(x,rows[i]))[0]
        assert a.shape==(60,84,768) and a.dtype==np.float16 and np.isfinite(a).all()
        file=LOG/'features'/f'{i}.npy'
        tmp=file.with_suffix('.partial.npy')
        np.save(tmp,a);tmp.replace(file)
        store.count+=1
        j=store.count
        if j in (1,3,len(todo)) or j%20==0:
            dt=time.monotonic()-start
            data=dict(done=count-len(todo)+j,stage_total=count,total=len(rows),seconds=round(dt,2),
                      remaining_s=round(dt/j*(len(todo)-j)),row=i)
            dump(LOG/'progress.json',data)
            print(time.strftime('%H:%M:%S'),data,flush=True)
    store.count=0
    render(todo,rows,store,provider=load_motion)
    assert all(complete(i) for i in range(count))

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):run(int(sys.argv[1]))
