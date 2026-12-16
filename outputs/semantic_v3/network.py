"""Identical V2 trunk and schedule, expanded output projection."""
from scorer import HERE,P,W,K,names,limits,mix,np,json
import semantic_net as v2
from semantic_net import torch,nn,F,read,N,D,J,time,copy,math
from inference import axes,videos

def decode(q,matrix):
    m=q[...,:K]@matrix
    s,c=F.normalize(q[...,K:K+2],dim=-1,eps=1e-5).unbind(-1)
    f,l,z,r,p,w=m.unbind(-1)
    a=w.deg2rad()
    pos=torch.stack([f*c-l*s,f*s+l*c,z,r/48,p/85],-1).clamp(-1,1)
    return torch.cat([pos,(s*a.cos()+c*a.sin()).unsqueeze(-1),(c*a.cos()-s*a.sin()).unsqueeze(-1)],-1)

class Model(v2.Model):
    def __init__(self):
        super().__init__()
        self.mix=torch.tensor(mix)
        self.actions[-1]=nn.Linear(160,4*(K+2))

    def forward(self,x,hide=None):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=(x.float()-self.mean)*self.inv
            if hide is not None:
                rec=raw.mean(2)
                rec=F.normalize(((rec-rec.mean(1,keepdim=True))@self.projection).float(),dim=-1)
                raw=raw.masked_fill(hide[:,:,None,None],0)
            h=self.spatial(raw)
            if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
            z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
            q=self.actions(z).reshape(-1,240,K+2).float()
            loss=0.
            if hide is not None:
                e=1-(F.normalize(self.restore(z).float(),dim=-1)*rec).sum(-1)
                loss=(e*hide).sum()/hide.sum().clamp_min(1)
        return q,loss

def target(y):
    return v2.target(y[...,K-13:])
def quality(x,y):
    return v2.quality(x,y[...,K-13:])
def objective(m,x,y,mask):
    q,ssl=m(x,mask)
    a,t=decode(q,m.mix),target(y)
    goal=y[:,:,:K]
    rule=((q[:,:,:K]-goal).square()*(1+3.*goal.abs())).mean()
    base=(q[:,:,K:]-y[:,:,K:K+2]).square().mean()
    e=a-t
    axes_loss=(e.square()*(1+1.4*t.abs())).mean()
    change=e.diff(dim=1).abs().mean()
    return torch.stack([rule,base,axes_loss,change,ssl])
def restore():
    m=Model()
    m.load_state_dict(torch.load(HERE/'best.pt',map_location='cpu',weights_only=True))
    assert np.array_equal(m.mix.numpy(),mix)
    return m.eval().cuda()
def actions(x):
    return torch.cat([torch.maximum(x[...,:K].clamp(max=1),x.new_tensor(limits)),x[...,K:]],-1)
