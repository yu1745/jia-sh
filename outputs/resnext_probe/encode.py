from weights import *
import sys,time,numpy as np,torch,timm
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import load_file
sys.path.insert(0,str(H.parent/'jepa'))
from features import frames,plan,backbone
torch.set_num_threads(3)
data=np.load(W/'semantic_v4/labels.npz')
rows=data['source_rows'];N=int(data['train_end']);D=int(data['dev_end'])
jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
assert np.array_equal(data['ids'],[jobs[i]['id'] for i in rows])
def rx(deep=False):
    net=timm.create_model(model,pretrained=False)
    net.load_state_dict(load_file(str(load())),strict=True)
    trunk=torch.nn.Sequential(*list(net.children())[:8 if deep else 7])
    return trunk.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last,dtype=torch.float16)
def inputnorm():
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    return mean,std
def resnext(x,net,mean,std,deep=False):
    u=((x.float()/255-mean)/std).view(240,192,112,3).permute(0,3,1,2).half()
    y=net(u)
    assert y.shape==((240,2048,6,4) if deep else (240,1024,12,7))
    return y.permute(0,2,3,1).reshape(60,4,-1,y.shape[1]).mean(1)
@torch.no_grad()
def extract(memory=False):
    start=time.time()
    deep='--deep' in sys.argv
    tag='resnext4' if deep else 'resnext'
    net=rx(deep)
    mean,std=inputnorm()
    buf=torch.zeros((4,60,192,112,3),dtype=torch.uint8,device='cuda')
    for _ in range(3):y=resnext(buf,net,mean,std,deep)
    assert torch.isfinite(y).all()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):y=resnext(buf,net,mean,std,deep)
    print('loaded',sum(p.numel() for p in net.parameters()),torch.cuda.max_memory_allocated()//2**20,time.time()-start)
    temp=P/f'{tag}.tmp.npy'
    out=(np.empty((len(rows),*y.shape),dtype='f2') if memory else
         np.lib.format.open_memmap(temp,mode='w+',dtype='f2',shape=(len(rows),*y.shape)))
    with ThreadPoolExecutor(4) as pool:
        queue={}
        for i,k in enumerate(rows):
            while len(queue)<6 and i+len(queue)<len(rows):
                j=i+len(queue);queue[j]=pool.submit(frames,jobs[rows[j]])
            buf.copy_(torch.from_numpy(queue.pop(i).result()))
            g.replay()
            out[i]=y.cpu().numpy()
            if i%100==0:print(i,round(time.time()-start,1),out[i].std(dtype='f'))
    if memory:
        print('in-memory extraction complete',time.time()-start)
        return torch.from_numpy(out)
    out.flush();del out
    np.save(P/'rows.npy',rows)
    temp.replace(P/f'{tag}.npy')
    print('done',time.time()-start)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):extract()
