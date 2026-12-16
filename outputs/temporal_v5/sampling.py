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

from video_encoder import Encoder, plan, indices, embed, encode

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
