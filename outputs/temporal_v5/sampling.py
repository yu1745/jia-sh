"""Sample the same 120 two-frame tubelets with four different attention layouts."""
from pathlib import Path
import sys, time, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'factorial_v5'
CACHE=ROOT.parents[1]/'cache/runs/temporal_v5'
CACHE.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(BASE),str(ROOT.parents[1]/'checkpoint')]
from dataset import n,N,D,L,recipes,lab,trainrows,P,W,vjread
import torch

def plan(key):
    if key=='A': return np.arange(120).reshape(2,10,6).transpose(0,2,1).reshape(12,10)
    if key in ['B','C']:return np.arange(120).reshape(-1,10 if key=='B' else 20)
    if key=='D':return np.arange(32)[None,:]+np.array([0,30,58,88])[:,None]
    raise ValueError(key)

def indices(key):
    ix=plan(key)
    assert np.array_equal(np.unique(ix),np.arange(120))
    assert np.all(np.diff(ix,axis=-1)==(6 if key=='A' else 1))
    # Pool into exactly the same four-frame output bins. A duplicated time has equal votes.
    assert np.all(ix.reshape(-1,2)[:,0]%2==0) if key!='A' else True
    pairs=[np.flatnonzero(ix.ravel()==i) for i in range(120)]
    first=np.array([p[0] for p in pairs]);last=np.array([p[-1] for p in pairs])
    assert np.array_equal(ix.ravel()[first],np.arange(120))
    assert np.array_equal(ix.ravel()[last],np.arange(120))
    return ix.shape[1],*[torch.as_tensor(a,device='cuda') for a in (ix.ravel(),first,last)]

def embed(core,rgb,mean,std):
    a=((rgb.float()/255-mean)/std).permute(0,3,1,2).reshape(12,20,3,384,224).transpose(1,2).contiguous().bfloat16()
    return (core.patch_embed(a)+core.video_mod_embed).reshape(120,336,768)

def encode(core,x,layout):
    t,ix,first,last=layout
    z=x.index_select(0,ix).reshape(-1,t*336,768)
    for blk in core.blocks:z=blk(z,T=t,H_patches=24,W_patches=14,mode='video')[0]
    z=core.norms_block[-1](z).reshape(-1,336,768)
    y=z.index_select(0,first)
    if t==32:y=(y.float()+z.index_select(0,last).float())*.5
    return y.reshape(60,2,12,2,7,2,768).mean((1,3,5)).half().reshape(60,84,768)

class Encoder:
    def __init__(self,keys='BCD'):
        import reproduce
        self.core=reproduce.core()
        self.keys=keys
        self.layouts=[indices(k) for k in keys]
        self.mean=torch.tensor([.485,.456,.406],device='cuda')
        self.std=torch.tensor([.229,.224,.225],device='cuda')
        self.buf=torch.zeros((240,384,224,3),dtype=torch.uint8,device='cuda')
        for _ in range(2):self.forward()
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=torch.cuda.current_stream()):self.out=self.forward()
        print('peak MiB',torch.cuda.max_memory_reserved()//2**20,flush=True)
    @torch.autocast('cuda',dtype=torch.bfloat16)
    def forward(self):
        z=embed(self.core,self.buf,self.mean,self.std)
        return torch.stack([encode(self.core,z,l) for l in self.layouts])
    def run(self,rgb):
        self.buf.copy_(torch.from_numpy(rgb))
        self.g.replay()
        return self.out.cpu().numpy()

@torch.inference_mode()
def bench():
    x=np.load(P/'check0.npy')
    enc=Encoder('ABCD')
    y=enc.run(x)
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(3):y=enc.run(x)
    print('seconds/window',round((time.perf_counter()-start)/3,3))
    assert np.isfinite(y).all()
    ref=torch.from_numpy(vjread(0)).reshape(60,84,768).float()
    cos=torch.nn.functional.cosine_similarity(torch.from_numpy(y).float(),ref,dim=-1).mean((1,2))
    print('cos vs A',cos)
    assert cos[0]>.9999
    for i,k in enumerate('ABCD'):
        print(k,plan(k).shape, 'std',y[i].std(dtype='f'))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):bench()
