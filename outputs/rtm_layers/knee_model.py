"""Light temporal readouts of frozen E203. All temporal operations use only one observed view."""
from recover_train import Head,nn,torch,F,ortho,np

def integrate(n=25):
    # Simultaneously fit relative positions and 1- and 4-sample differences.
    eye=torch.eye(n,dtype=torch.float64)
    mats=[eye,eye[1:]-eye[:-1],eye[4:]-eye[:-4]]
    a=torch.cat(mats)
    weight=torch.repeat_interleave(torch.tensor([1.,12.,3.],dtype=a.dtype),torch.tensor([n,n-1,n-4]))
    atw=a.T*weight
    return torch.linalg.solve(atw@a,atw).float()

class Context(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.pose=nn.Sequential(nn.Linear(218,128),nn.GELU(),nn.Linear(128,96))
        self.img=nn.Sequential(nn.LayerNorm(952),nn.Linear(952,96),nn.GELU(),nn.Dropout(.16),nn.Linear(96,96))
        self.motion=nn.Sequential(nn.Linear(218,96),nn.GELU(),nn.Linear(96,96))
        self.layers=nn.ModuleList()
        for i,d in enumerate([1,2,4,1]):
            if kind=='A' and i in (1,2):
                block=nn.TransformerEncoderLayer(96,4,144,dropout=.12,batch_first=True,norm_first=True,activation='gelu')
            else:
                block=nn.Sequential(nn.GroupNorm(1,96),nn.Conv1d(96,96,3,dilation=d,padding=d,padding_mode='replicate'),
                                    nn.GELU(),nn.Dropout(.15),nn.Conv1d(96,96,1))
            self.layers.append(block)
    def forward(self,x):
        p=x[:,:,:218]
        # Centering the entire geometric stream separates relative change from static appearance.
        a=self.pose(p)+self.img(x[:,:,218:])+self.motion(((p-p.mean(1,keepdim=True))*4).clamp(-5,5))
        for b in self.layers:
            if isinstance(b,nn.Sequential):a=a+b(a.transpose(1,2)).transpose(1,2)
            else:a=b(a)
        return a

class Readout(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.body=Context('A' if mode in 'LRSTWFB' else mode)
        self.out=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,96),nn.GELU(),nn.Linear(96,dict(V=3,O=8).get(mode,1)))
        if mode=='V':self.register_buffer('ls',integrate())
    def forward(self,x):
        y=self.out(self.body(x)).float()
        if self.mode=='O':
            uv=x[:,:,:2]+y[:,:,:2]*.06
            return torch.cat([uv-uv[:,:1],x[:,:,3:9]+.35*y[:,:,2:]],-1)
        z=y[:,:,0]*.2
        if self.mode=='V':
            pieces=torch.cat([z,y[:,1:,1]*.04,y[:,4:,2]*.12],dim=1)
            with torch.autocast('cuda',enabled=False):z=pieces@self.ls.T
        return z-z[:,:1]

def make(m):
    return Head(m) if m in ('H','K') else Readout(m)
