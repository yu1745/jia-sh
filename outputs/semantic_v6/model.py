"""C40 inference runtime. Requires the packaged checkpoint, no training or label files."""
from pathlib import Path
import sys
import torch
from torch import nn
import numpy as np
from scipy.ndimage import gaussian_filter1d
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
OUT=PROJECT/'cache/runs/semantic_v6'
WEIGHTS=PROJECT/'artifacts/runs/semantic_v6/c40.pt'
sys.path[:0]=[str(HERE.parent/'jepa'),str(HERE.parent/'jepa/upstream'),str(HERE.parent/'temporal_v5')]
from probe_train import Grid,Block
from video_encoder import Encoder

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        for k,size in [('mean',768),('inv',768),('center',32),('scale',32)]:
            self.register_buffer(k,torch.zeros(size))
        self.spatial=nn.Sequential(Grid(768),nn.Linear(1152,160),nn.LayerNorm(160),nn.GELU())
        self.local=nn.Sequential(*[Block(160,d) for d in (1,2,4)])
        self.pos=nn.Parameter(torch.zeros(1,60,160))
        self.transformer=nn.Sequential(*[nn.TransformerEncoderLayer(160,5,480,.08,'gelu',batch_first=True,norm_first=True) for i in range(2)])
        self.token=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,96),nn.LayerNorm(96))
        self.actions=nn.Sequential(nn.Linear(96,160),nn.GELU(),nn.Linear(160,4*34))

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.spatial((x.float()-self.mean)*self.inv)
            z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
            p=self.actions(z).reshape(-1,240,34).float()
        return (p[:,:,:32]*self.scale+self.center).clamp(-1,1),p[:,:,32:]

class ActionFirst(Head):
    """Two separate MLPs share a contextual token, with no axis decoder."""
    def __init__(self):
        super().__init__()
        self.actions[-1]=nn.Linear(160,4*32)
        self.heading=nn.Sequential(nn.Linear(96,160),nn.GELU(),nn.Linear(160,4*2))
        self.mask=nn.Parameter(torch.zeros(1,1,160))

    def forward(self,x,hide=None,*,standardized=False):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            x=(x.float()-self.mean)*self.inv
            if hide is not None:x=x.masked_fill(hide[:,:,None,None],0)
            h=self.spatial(x)
            if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
            z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
            q=self.actions(z).reshape(-1,240,32).float()
            yaw=self.heading(z).reshape(-1,240,2).float()
        return (q if standardized else (q*self.scale+self.center).clamp(-1,1)),yaw

def load(path=WEIGHTS):
    from app.vjepa_2_1.models.vision_transformer import vit_base
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    if bundle['format'] not in ('c40-1','c40-actions'):raise ValueError('Unsupported checkpoint format')
    core=vit_base(patch_size=16,img_size=(384,384),num_frames=64,tubelet_size=2,use_sdpa=True,
        use_SiLU=False,wide_SiLU=True,uniform_power=False,use_rope=True,img_temporal_dim_size=1,
        interpolate_rope=True,handle_nonsquare_inputs=True)
    core.load_state_dict(bundle['encoder'],strict=True,assign=True)
    net=ActionFirst() if bundle['format']=='c40-actions' else Head()
    net.load_state_dict(bundle['head'],strict=True)
    return Encoder('C',core.eval().requires_grad_(False).cuda()),net.eval().cuda(),bundle['names']

def merge(q,heading,starts,n):
    if n<1 or starts[0]!=0 or starts[-1]+240< n:raise ValueError('Incomplete timeline')
    count=max(240,n)
    w=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
    total=np.zeros((count,1))
    v=np.zeros((count,34))
    for start,x,h in zip(starts,q,heading,strict=True):
        v[start:start+240]+=np.column_stack([x,h])*w
        total[start:start+240]+=w
    if total.min()<=0:raise ValueError('Window gaps')
    # Blend sine and cosine, never arithmetic averages across the angle seam.
    v=gaussian_filter1d((v/total)[:n],1.3,axis=0)
    if not np.isfinite(v).all():raise ValueError('Non-finite network output')
    return v[:,:32].astype('f'),np.degrees(np.arctan2(v[:,32],v[:,33])).astype('f')
