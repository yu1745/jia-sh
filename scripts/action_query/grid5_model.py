"""One independently optimized full-attention spatial grid per output."""
from roll8_grid import GridRoll,torch,np,nn
from grid5_data import SAVE,OUT,read,atomic,digest,wrap
from dance_batch_fit import checkpoint,seeds

TASKS=('pitch','yaw','roll','squat','arm','base_pitch')
from functools import lru_cache
@lru_cache(maxsize=1)
def meta():
    return digest([read(OUT/'plan.json'),read(OUT/'encoder.json'),'grid5-v1'])

class GridAxis(GridRoll):
    def __init__(self,key):
        super().__init__()
        self.key=key
        if key=='yaw':self.head[-1]=nn.Linear(128,16)
        if key=='squat':nn.init.constant_(self.head[-1].bias,-2.)
    def forward(self,x):
        if self.key=='roll':return super().forward(x)
        f=self.spatial(self.proj(x).flatten(2))
        z=self.motion(torch.cat([f,f-f.mean(1,keepdim=True)],2))+self.pos
        raw=self.head(self.blocks(z)).flatten(1).float()
        if self.key=='yaw':return raw.reshape(-1,240,2)
        return raw.tanh() if self.key.endswith('pitch') else raw.sigmoid()

def model(key,seed,old=False):
    torch.manual_seed(seed)
    net=GridAxis(key)
    if old:
        assert key=='roll'
        obj=torch.load(checkpoint('dance',seed,4),map_location='cpu',weights_only=True)
        net.load_state_dict(obj['model'])
    return net

def load(key,seed):
    m=model(key,seed)
    data=torch.load(SAVE/f'{key}_{seed}.pt',map_location='cpu',weights_only=True)
    assert data['key']==key and data['seed']==seed and data['signature']==meta()
    m.load_state_dict(data['model'])
    return m.cuda().eval()

def physical(k,p):
    if k=='yaw':return torch.atan2(p[...,0],p[...,1]).rad2deg()
    if k=='roll':return p*25
    if k.endswith('pitch'):return p*40
    return p

def diff(k,p,t):
    e=p-t
    return (e+180)%360-180 if k=='yaw' else e

def loss(k,p,y):
    # y: pitch, yaw, roll, squat, arm, trunk. Only adjacent study rows
    # (8:12) and the two final legacy roll rows (12:14) are matched.
    if k=='yaw':
        a=y[:,1].deg2rad()
        e=p-torch.stack([a.sin(),a.cos()],-1)
        return (e.square().mean()+.22*(e[:,8:]-e[:,:-8]).square().mean()
                +.05*(p.square().sum(-1)-1).square().mean()+.04*p.diff(dim=1).square().mean())
    if k.endswith('pitch') or k=='roll':
        pitch=k!='roll'
        t=y[:,0]/40 if pitch else y[:,2]/25
        e=p-t
        weight=(1+(2.5 if pitch else 1.)*t.abs())
        weight=weight*(1+(.5*y[:,1].deg2rad().cos().square() if pitch else y[:,1].deg2rad().sin().square()))
        v=(weight*e.square()).mean()+.30*(e[:,6:]-e[:,:-6]).square().mean()+.15*p.diff(dim=1).square().mean()
        if k!='base_pitch':v=v+.35*(e[8:12:2]-e[9:12:2]).square().mean()
        if k=='roll':v=v+.18*(e[12]-e[13]).square().mean()
        return v
    t=y[:,3 if k=='squat' else 4]
    e=p-t
    w=(1+1.35*t) if k=='squat' else (1+.4*(1-t))
    return (w*e.square()).mean()+.30*(e[:,8:]-e[:,:-8]).square().mean()+.1*p.diff(dim=1).square().mean()

@torch.no_grad()
def raw(net,x):
    net.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([net(part.cuda()) for part in x.split(12)],0)

def predict(key,nets,x):
    ps=[raw(net,x) for net in nets]
    if key=='yaw':
        ps=[torch.nn.functional.normalize(p,dim=-1,eps=.001) for p in ps]
    return physical(key,torch.stack(ps).mean(0)).cpu().numpy()
