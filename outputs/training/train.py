"""Offline fusion pilot. Run after features.py."""
import time,csv,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
def clip(id):
    a=np.load(HERE.parents[1]/'work'/f'rocket_{id}_cache.npz')
    labels=np.load(HERE.parent/'labels'/f'{id}.npz')
    f=a['frames']
    xy=a['xy']
    kp=xy[:,:34].reshape(-1,17,2)
    local=(kp-xy[:,None,34:36])/xy[:,None,36:]
    pose=np.c_[local.reshape(len(f),34),xy[:,34:],np.diff(xy,axis=0,prepend=xy[:1])*30]
    x,y,z,w=labels['rotation_xyzw'][f].T
    # first two columns of the rotation matrix
    rot=np.c_[1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)]
    vel=(labels['position'][f]-labels['position'][f-1])
    return pose,a['features'],np.c_[vel,rot]
class Fusion(nn.Module):
    def __init__(self,d=96):
        super().__init__()
        self.pose=nn.Sequential(nn.Conv1d(74,d,3,padding=1),nn.GELU(),nn.Conv1d(d,d,3,padding=2,dilation=2))
        self.rgb=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,d))
        self.space=nn.Parameter(torch.randn(1,16,d)*.05)
        self.axes=nn.Parameter(torch.randn(1,6,d)*.2)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.temporal=nn.Sequential(nn.Conv1d(d,d,3,padding=1),nn.GELU(),nn.Conv1d(d,d,3,padding=3,dilation=3))
        self.time=nn.TransformerEncoderLayer(d,4,2*d,dropout=0.,batch_first=True,norm_first=True)
        self.xyz=nn.Linear(d,1)
        self.rot=nn.Linear(3*d,6)
    def forward(self,p,v):
        b,t,_=p.shape
        q=self.pose(p.transpose(1,2)).transpose(1,2).reshape(b*t,1,-1)+self.axes
        k=self.rgb(v.flatten(0,1))+self.space
        a=q+self.attn(q,k,k,need_weights=False)[0]
        a=a.reshape(b,t,6,-1).transpose(1,2).reshape(b*6,t,-1)
        a=self.time(a+self.temporal(a.transpose(1,2)).transpose(1,2))
        a=a.reshape(b,6,t,-1).transpose(1,2)
        return torch.cat([self.xyz(a[:,:,:3]).squeeze(-1),self.rot(a[:,:,3:].flatten(2))],-1)
def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    p,v,y=[torch.tensor(np.stack(z),device='cuda',dtype=torch.float32) for z in zip(*map(clip,[1,3,12]))]
    std=y[:2,:,:3].flatten(0,1).std(0).clamp_min(.01)
    y[:,:,:3]/=std
    model=Fusion().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,fused=True)
    print('parameters',sum(x.numel() for x in model.parameters()))
    def loss(a,b):
        return F.smooth_l1_loss(a[...,:3],b[...,:3])+F.mse_loss(a[...,3:],b[...,3:])
    @torch.no_grad()
    def evaluate():
        model.eval()
        pred=model(p,v)
        train=loss(pred[:2],y[:2]).item()
        val=loss(pred[2],y[2]).item()
        model.train()
        return train,val
    rows=[]
    for step in range(201):
        if step:
            idx=torch.randint(2,(4,1),device='cuda')
            f=torch.randint(132,(4,1),device='cuda')+torch.arange(49,device='cuda')
            opt.zero_grad(set_to_none=True)
            z=loss(model(p[idx,f],v[idx,f]),y[idx,f])
            z.backward()
            if step==1:
                for block in (model.pose,model.rgb,model.attn):
                    assert sum(m.grad.abs().sum() for m in block.parameters())>0
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step in (0,1,5,10,20,50,100,150,200):
            train,val=evaluate()
            if not step:start=time.perf_counter()
            row=(step,round(time.perf_counter()-start,3),train,val)
            rows.append(row);print(row,flush=True)
    with (HERE/'pilot.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['step','elapsed_s','train','heldout_12']);w.writerows(rows)
    torch.save(dict(model=model.state_dict(),scale=std,step=200),HERE/'pilot.pt')
    print('peak MiB',torch.cuda.max_memory_allocated()/2**20)
if __name__=='__main__':main()
