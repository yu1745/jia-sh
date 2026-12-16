"""Canonical single-person crops covering exactly the original frozen YOLOX ROI."""
from pathlib import Path
import numpy as np,json,sys,time,os,torch
import torch.nn.functional as F
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'rtm_layers'
L=H/'pose_compare';B=W/'pose_compare'
for d in [L,B]:d.mkdir(exist_ok=True)
jobs=json.loads((H/'jobs.json').read_text())
torch.set_num_threads(4)
def build():
    if (B/'roi.npy').exists():return
    boxes=[];z=[];sc=[];grids=[]
    dst=np.lib.format.open_memmap(B/'im_tmp.npy',mode='w+',dtype='u1',shape=(len(jobs),25,192,108,3))
    for i,c in enumerate(jobs):
        dst[i]=np.load(P/f'frames/{i}.npy')
        with np.load(P/f'full/{i}.npz') as f:
            boxes.append(f['crops']);z.append(f['z']);sc.append(f['score'])
    dst.flush();del dst
    np.savez(B/'rtm.npz',box=boxes,z=z,score=sc)
    os.replace(B/'im_tmp.npy',B/'roi.npy')

def batches(start=0,size=4):
    a=np.load(B/'roi.npy',mmap_mode='r')
    box=np.load(B/'rtm.npz')['box']
    for i in range(start,len(a),size):
        im=torch.as_tensor(a[i:i+size].copy(),device='cuda').flatten(0,1).permute(0,3,1,2).float()
        b=torch.as_tensor(box[i:i+size],device='cuda').flatten(0,1)
        yield i,im,b
def crop(im,b,h,w,span):
    # span in input tensor pixels corresponding to the width of one original square ROI
    x=(torch.arange(w,device='cuda')-(w-1)/2)/span
    y=(torch.arange(h,device='cuda')-(h-1)/2)/span
    xy=torch.stack(torch.meshgrid(x,y,indexing='xy'),-1)[None]
    p=xy*b[:,None,None,2:]+b[:,None,None,:2]+.5
    grid=torch.stack([p[...,0]*(2/108)-1,p[...,1]*(2/192)-1],-1)
    return F.grid_sample(im,grid,padding_mode='border',align_corners=False).round()
def refine(heat):
    n,c,h,w=heat.shape
    conf,idx=heat.flatten(2).max(2)
    x=idx%w;y=idx//w
    t=heat.float().clamp_min(.0001).log().flatten(2)
    def off(d):
        up=t.gather(2,(idx+d).clamp(0,h*w-1)[...,None]).squeeze(2)
        down=t.gather(2,(idx-d).clamp(0,h*w-1)[...,None]).squeeze(2)
        return (.5*(up-down)/(2*conf.float().clamp_min(.0001).log()-up-down).clamp_min(.00001)).clamp(-.5,.5)
    return x+off(1),y+off(w),conf.float()
def save(name,z,grids,elapsed):
    z=np.concatenate(z).reshape(-1,25,17,3)
    assert np.isfinite(z).all() and len(z)==len(jobs)
    np.save(B/f'{name}.npy',z)
    if grids:
        a=np.concatenate(grids)
        assert np.isfinite(a).all()
        np.save(B/f'{name}_grid.npy',a.reshape(len(jobs),25,48,-1))
    print(name,'saved',len(z),round(elapsed,2),z[0,0,0],flush=True)
if __name__=='__main__':build()
