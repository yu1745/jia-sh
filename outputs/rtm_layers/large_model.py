"""S unchanged, O as an XY and rotation control. Q, R and J train rotation alone."""
from knee_model import Context,make,torch,nn,F,ortho
from knee_train import loss as prior_loss,rot6
class Angular(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.mode=m
        self.ctx=Context('A')
        if m=='J':
            # Six spatial summaries from all 17 joint descriptors, with a window-dependent readout.
            self.local=nn.Sequential(nn.LayerNorm(24),nn.Linear(24,32),nn.GELU())
            self.position=nn.Parameter(torch.randn(17,32)*.15)
            self.weights=nn.Linear(96,6*32)
            self.project=nn.Sequential(nn.Linear(6*32,96),nn.GELU(),nn.Dropout(.12))
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,128),nn.GELU(),nn.Linear(128,6))
    def forward(self,x):
        a=self.ctx(x)
        if self.mode=='J':
            v=self.local(x[:,:,-408:].unflatten(-1,(17,24)))+self.position
            q=self.weights(a).unflatten(-1,(6,32))
            w=torch.softmax(q@v.transpose(-2,-1)/32**.5,-1)
            a=a+self.project((w@v).flatten(2))
        pred=self.head(a).float()
        return pred if self.mode=='Q' else x[:,:,3:9]+.5*pred

def net(m):
    if m in ('same','cont','mix'):return make('S')
    if m=='O':return make(m)
    return Angular('Q' if m in ('Qlong','Qhard') else m)

def depthloss(p,t):
    l=prior_loss('S',p,t)
    delta=p[:,4:]-p[:,:-4]
    true=t[:,4:,2]-t[:,:-4,2]
    return l+2.5*((true.abs()<.02)*F.relu((delta-true).abs()-.01)).mean()
def angleloss(p,t):
    gt=t[:,:,3:12].unflatten(-1,(3,3))
    err=ortho(p)-gt
    # Chord distance avoids acos gradients at zero, plus temporal and 6D regularization.
    chord=(err.square().sum((-1,-2))+.0001).sqrt()
    return chord.mean()+.24*err.diff(dim=1).abs().mean()+.4*abs(p-rot6(gt)).mean()
def reverse(a):
    b=a[16:].flip(1)
    return torch.cat([a[:16],torch.cat((b[:,:,:3]-b[:,:1,:3],b[:,:,3:]),2)])
def rot_error(p,t):
    true=t[:,:,3:12]
    return torch.rad2deg(torch.acos((((ortho(p).flatten(2)*true).sum(-1)-1)/2).clamp(-1,1))).mean()
