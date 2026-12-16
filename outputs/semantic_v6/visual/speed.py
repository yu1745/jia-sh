from encode import *
from fast_rope import optimize
import gc
def measure(core,x):
    m=Encoder('C',core)
    a=m.run(x);ts=[]
    for _ in range(3):
        t=time.perf_counter();m.run(x);ts.append((time.perf_counter()-t)*1000)
    return a,ts

with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
    x=np.load(P/'check0.npy')
    report={}
    for key in 'BL':
        core=backbone(key)
        ref,t=measure(core,x)
        q,u=measure(optimize(core),x)
        cos=float(torch.nn.functional.cosine_similarity(torch.from_numpy(q).float(),torch.from_numpy(ref).float(),dim=-1).mean())
        report[key]=dict(raw=t,fused=u,cosine=cos,match=float((q==ref).mean()),max=float(np.max(abs(q-ref))))
        print(key,report[key],flush=True)
        del core;gc.collect();torch.cuda.empty_cache()
    (ROOT/'speed.json').write_text(json.dumps(report,indent=2))
