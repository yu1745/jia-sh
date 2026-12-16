from dataset import *
import sys,time,inspect,hashlib
sys.path[:0]=[str(O/'resnext_probe'),str(O/'pure'),str(O/'semantic_v5')]
from encode import rx,inputnorm,torch
import render8 as r
def convert(buf):
    pixels=np.frombuffer(buf,np.uint8).reshape(4608,4320,4)[::-1,:,:3]
    x=pixels.reshape(12,384,20,216,3).transpose(0,2,1,3,4)
    return np.pad(x.reshape(240,384,216,3),((0,0),(0,0),(4,4),(0,0)),constant_values=127)
def encode(x,net,mean,std):
    u=((x.float()/255-mean)/std).permute(0,3,1,2).half()
    y=net(u)
    assert y.shape==(80,1024,24,14)
    return y.permute(0,2,3,1).reshape(20,4,12,2,7,2,1024).mean((1,3,5)).reshape(20,84,1024)
@torch.no_grad()
def main():
    home=P/'render';home.mkdir(exist_ok=True)
    (P/'rx').mkdir(exist_ok=True)
    path=P/'manifest.sha256'
    digest=hashlib.sha256(json.dumps(recipes,sort_keys=True).encode()).hexdigest()
    if path.exists():assert digest==path.read_text()
    else:path.write_text(digest)
    net=rx();mean,std=inputnorm()
    buf=torch.zeros((80,384,224,3),dtype=torch.uint8,device='cuda')
    for _ in range(3):y=encode(buf,net,mean,std)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):y=encode(buf,net,mean,std)
    print(torch.cuda.max_memory_allocated()//2**20,flush=True)
    env=dict(r.env,build=lambda mode:None,convert=convert,P=home)
    exec(inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=180'),env)
    samples=[0,N,D,D+65,D+130,L,L+299,L+379]
    ids=list(dict.fromkeys(samples+list(range(n))))
    todo=[i for i in ids if not rxpath(i).exists()]
    def save(k,x):
        i=todo[k]
        if i in samples:np.save(P/f'check{i}.npy',x)
        out=[]
        for a in np.split(x,3):
            buf.copy_(torch.from_numpy(a));g.replay();out.append(y.clone())
        v=torch.cat(out).cpu().numpy()
        assert np.isfinite(v).all() and v.std(dtype='f')>.01
        tmp=rxpath(i).with_suffix('.part.npy');np.save(tmp,v);tmp.replace(rxpath(i))
    workers=int(sys.argv[1]) if len(sys.argv)>1 else 2
    if todo:print(env['render']([recipes[i] for i in todo],save,workers))
    assert all(rxpath(i).exists() for i in range(n))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
