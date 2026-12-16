"""Only scale the pure action model. Reuse its optimizer, data order and EMA unchanged."""
import sys,gc,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
sys.path.insert(0,str(HERE.parents[1]/'temporal_v5'))
from actions import Motion, features, train_phase, D,L,n,N,torch,np,nn,CACHE,location
from probe_train import Block
CONFIG={'S':(160,2,96),'M':(320,4,192),'L':(512,6,320)}
SAVE=PROJECT/'artifacts/runs/c40_scale'
LOG=PROJECT/'cache/runs/c40_scale'
LOG.mkdir(exist_ok=True,parents=True)

class Scaled(Motion):
    def __init__(self,size):
        super().__init__()
        if size=='S':return
        width,depth,token=CONFIG[size]
        self.spatial[1]=nn.Linear(1152,width)
        self.spatial[2]=nn.LayerNorm(width)
        self.local=nn.Sequential(*[Block(width,d) for d in (1,2,4)])
        self.pos=nn.Parameter(torch.randn(1,60,width)*.03)
        self.mask=nn.Parameter(torch.randn(1,1,width)*.03)
        self.transformer=nn.Sequential(*[nn.TransformerEncoderLayer(
            width,width//32,3*width,.08,'gelu',batch_first=True,norm_first=True) for _ in range(depth)])
        self.token=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,token),nn.LayerNorm(token))
        self.actions=nn.Sequential(nn.Linear(token,width),nn.GELU(),nn.Linear(width,128))

def checkpoint(size,label):
    return (location('C','pure') if size=='S' else SAVE/size)/(label+'.pt')

def build(size,label=None):
    torch.manual_seed(1303)
    model=Scaled(size)
    if label:model.load_state_dict(torch.load(checkpoint(size,label),weights_only=True,map_location='cpu'))
    assert not hasattr(model,'six') and not hasattr(model,'heading')
    return model

def train(sizes):
    for size in CONFIG:
        print(size,CONFIG[size],sum(p.numel() for p in build(size).parameters()),flush=True)
    x=features('C',np.r_[0:D,L:n])
    for size in sizes:
        assert size in ('M','L')
        for second in (False,True):
            train_phase(size,'pure',second,x,folder=SAVE/size,logs=LOG,
                        factory=lambda resume:build(size,'pre' if resume else None))
            torch.cuda.synchronize()
            print('peak MiB',torch.cuda.max_memory_reserved()//2**20,flush=True)
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):train(sys.argv[1:] or ['M','L'])
