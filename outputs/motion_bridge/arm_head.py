"""Lightweight readout for optional screen-motion diagnostics."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
class Probe(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.inp=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,160),nn.GELU())
        self.layers=nn.ModuleList([nn.Sequential(nn.GroupNorm(8,160),nn.Conv1d(160,160,5,padding=2*i,dilation=i),
                                                nn.GELU(),nn.Dropout(.07),nn.Conv1d(160,160,1)) for i in [1,2,4,1]])
        self.head=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,128),nn.GELU(),nn.Linear(128,60))
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.inp(x.float()).transpose(1,2)
            for block in self.layers:h=h+block(h)
            return self.head(h.transpose(1,2)).float().reshape(-1,240,15)
def loadprobe(tag,width):
    model=Probe(width).cuda()
    model.load_state_dict(torch.load(HERE/f'{tag}.pt',weights_only=True))
    return model.requires_grad_(False).eval()

@torch.inference_mode()
def compress(z,mu,proj):
    h=(z.float()-mu)@proj
    g=h[...,:48].reshape(-1,12,7,48).permute(0,3,1,2)
    g=F.adaptive_avg_pool2d(g,(6,4)).permute(0,2,3,1).reshape(len(z),60,-1)
    return torch.cat([h.mean(2),g],-1).half().cpu().numpy()
