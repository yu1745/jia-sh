"""Optional PyTorch example. Last dimension: XYZ + quaternion XYZW."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

def loss(pred, target, position_scale=1., rotation_weight=1.):
    if position_scale <= 0: raise ValueError('Expected positive distance scale')
    xyz=F.smooth_l1_loss((pred[...,:3]-target[...,:3])/position_scale,
                          torch.zeros_like(pred[...,:3]))
    a=F.normalize(pred[...,3:],dim=-1)
    b=F.normalize(target[...,3:],dim=-1)
    # q and -q represent the same orientation.
    rot=torch.minimum((a-b).square().sum(-1),(a+b).square().sum(-1)).mean()
    return xyz+rotation_weight*rot

if __name__=='__main__':
    torch.manual_seed(4)
    for path in sorted((Path(__file__).parent/'labels').glob('*.npz')):
        with np.load(path) as a:
            y=torch.tensor(np.c_[a['position_return'],a['rotation_xyzw']],dtype=torch.float32)
        flip=y.clone()
        flip[:,3:]*=-1
        assert loss(flip,y).item()==0
        pred=(y+torch.randn_like(y)*.1).requires_grad_()
        before=loss(pred,y)
        before.backward()
        assert torch.isfinite(pred.grad).all() and (pred.grad.abs().sum(0)>0).all()
        after=loss(pred.detach()-len(y)*.1*pred.grad,y)
        assert after<before
        print(path.name,len(y),before.item(),after.item())
