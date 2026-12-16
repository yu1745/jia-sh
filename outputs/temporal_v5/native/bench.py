"""Same eight rigs and camera recipes for both backends. No training or cache overwrites."""
import sys,json,time,inspect
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
TEMP=PROJECT/'cache/runs/native_render'
TEMP.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PROJECT/'outputs/factorial_v5'))
from dataset import recipes
clock=time.perf_counter
def ids():
    rng=np.random.default_rng(42)
    subset=[0,1196,1238,1433]
    for _ in range(2):
        for wear in sorted(set(c['wear'] for c in recipes)):
            options=[i for i,c in enumerate(recipes) if c['wear']==wear and i not in subset]
            subset.append(int(rng.choice(options)))
    return subset

def legacy():
    sys.path.insert(0,str(HERE.parent))
    from cache_features import r,convert
    home=TEMP/'ref';home.mkdir(exist_ok=True)
    costs=[]
    def convert_time(buf):
        t=clock()
        rgb=convert(buf)
        costs.append(clock()-t)
        return rgb
    env=dict(r.env,build=lambda mode:None,convert=convert_time,P=home)
    script=inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=180')
    exec(script,env)
    rows=ids()
    frames={};timing=[]
    def store(j,x):
        timing.append(clock())
        frames[rows[j]]=x
    env['render']([recipes[i] for i in rows],store,1)
    result={'rows':rows,'ms':np.diff(timing[3:]).mean()*1000,'unpack_ms':np.mean(costs[4:])*1000}
    print(result,flush=True)
    (TEMP/'legacy.json').write_text(json.dumps(result))
    for i,x in frames.items():np.save(TEMP/f'{i}.npy',x)

def inference():
    sys.path.insert(0,str(PROJECT/'outputs/semantic_v6/visual'))
    from encode import backbone,Encoder,torch
    x=np.load(TEMP/'0.npy')
    result={}
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for k in 'BL':
            m=Encoder('C',backbone(k))
            m.run(x)
            ts=[]
            for _ in range(4):
                t=clock();v=m.run(x);ts.append((clock()-t)*1000)
            result[k]=np.mean(ts)
            print(k,ts,flush=True)
            del m;torch.cuda.empty_cache()
    (TEMP/'inference.json').write_text(json.dumps(result))

if __name__=='__main__':
    if 'ref' in sys.argv:legacy()
    if 'infer' in sys.argv:inference()
