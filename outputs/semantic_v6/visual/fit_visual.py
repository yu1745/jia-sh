"""One fixed S head, identical sample order and optimizer in both trials."""
from fetch import HERE,PROJECT,ROOT
from pathlib import Path
import sys,json,time,gc,hashlib
sys.path[:0]=[str(HERE.parent/'scale'),str(HERE.parents[1]/'temporal_v5')]
from sweep import build,train_phase,torch,np,nn,D,L,N,n
from concurrent.futures import ThreadPoolExecutor
SAVE=PROJECT/'artifacts/runs/c40_visual/native01'
SAVE.mkdir(exist_ok=True,parents=True)

def read(k,i):return np.load(ROOT/k/f'{i}.npy',mmap_mode='c')
def model(k,stage=None):
    net=build('S')
    assert sum(p.numel() for p in net.parameters())==1124032
    if stage:net.load_state_dict(torch.load(SAVE/k/f'{stage}.pt',map_location='cpu',weights_only=True))
    return net

def adapter(k):
    target=SAVE/k/'pca.pt'
    if target.exists():return torch.load(target,map_location='cpu',weights_only=True)
    target.parent.mkdir(exist_ok=True,parents=True)
    def sample(i):return np.array(read(k,i)[::6,::4])
    with ThreadPoolExecutor(4) as pool:
        a=np.stack(list(pool.map(sample,range(0,N,5))))
    z=torch.from_numpy(a.reshape(-1,a.shape[-1])).double()
    mu=z.mean(dim=0)
    z-=mu
    eig,u=torch.linalg.eigh(z.T@z)
    u=u[:,-768:].flip(1)
    u*=torch.sign(u[u.abs().argmax(0),torch.arange(768)])
    assert torch.allclose(u.T@u,torch.eye(768,dtype=u.dtype),atol=1e-8)
    info={'center':mu.float(),'axes':u.float(),'energy':float(eig[-768:].sum()/eig.sum()),'samples':len(z)}
    tmp=target.with_suffix('.partial')
    torch.save(info,tmp);tmp.replace(target)
    print(k,'PCA',info['samples'],info['energy'],flush=True)
    return info

def projected(k,indices):
    p=adapter(k)
    axes=p['axes'].cuda()
    center=p['center'].cuda()
    data=torch.empty(len(indices),60,84,768,dtype=torch.float16)
    def one(i):return np.array(read(k,i))
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(indices),8):
            z=torch.from_numpy(np.stack(list(pool.map(one,indices[i:i+8])))).cuda().float()
            v=(z-center)@axes
            data[i:i+len(z)].copy_(v.half())
    return data

def train(k):
    adapter(k)
    if (SAVE/k/'final.pt').exists():return
    idx=np.r_[0:D,L:n]
    x=projected(k,idx)
    assert len(x)==1769
    for second in (False,True):
        train_phase(k,'pure',second,x,folder=SAVE/k,logs=ROOT,
                    factory=lambda resume:model(k,'pre' if resume else None))
        torch.cuda.synchronize()
        gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in 'BL':train(k)
