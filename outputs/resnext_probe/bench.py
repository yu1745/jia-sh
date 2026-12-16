"""Synchronized GPU-only latency on one common 240-frame clip, no video I/O."""
from encode import *
import gc
@torch.inference_mode()
def measure(tag,buf):
    deep=tag=='resnext4'
    net=backbone() if tag=='vjepa' else rx(deep)
    mean,std=inputnorm()
    @torch.autocast('cuda',dtype=torch.bfloat16)
    def video():
        z=net(((buf.float()/255-mean)/std).permute(0,4,1,2,3).bfloat16())
        return z.view(60,2,84,768).float().mean(1).half()
    run=video if tag=='vjepa' else lambda:resnext(buf,net,mean,std,deep)
    for _ in range(4):v=run()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):v=run()
    for _ in range(4):g.replay()
    torch.cuda.synchronize()
    times=[]
    for _ in range(20):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();g.replay();b.record()
        b.synchronize();times.append(a.elapsed_time(b))
    result=dict(median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
        frozen=sum(x.numel() for x in net.parameters()),shape=list(v.shape),cache_mib=v.numel()*2/2**20)
    print(tag,result,flush=True)
    return result
def main():
    buf=torch.from_numpy(frames(jobs[rows[D]])).cuda()
    data={}
    for tag in ('vjepa','resnext','resnext4'):
        data[tag]=measure(tag,buf)
        gc.collect();torch.cuda.empty_cache()
    (H/'latency.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
