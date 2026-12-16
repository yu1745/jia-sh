"""Factorial test on D. Frozen cached RTMPose grids and the same temporal training loop."""
from train import H, P, Layer, geometry, train, nn, torch, np, json, time, sys
Q=H/'refined'
Q.mkdir(exist_ok=True)
SEEDS=(203,517,941)

def load_tracks(meta):
    start=time.time()
    jobs=json.loads((H/'jobs.json').read_text())
    gt=np.load(P/'truth.npy')
    grids=np.empty((len(meta),25,768,8,6),'e')
    features=[];aux=[]
    for k,r in enumerate(meta):
        i=r['i']
        with np.load(P/('crop' if r['crop'] else 'full')/f'{i}.npz') as f:
            z=f['z'];score=f['score']
            features.append(geometry(z,f['crops'],score,jobs[i]['fov']))
            aux.append(z)
            grids[k]=f['D']
    grid=torch.from_numpy(grids)
    print('cached windows',len(meta),'seconds',round(time.time()-start,1),flush=True)
    return dict(x=torch.from_numpy(np.stack(features)),aux=torch.from_numpy(np.stack(aux)),
                y=torch.from_numpy(gt[[r['i'] for r in meta],:,:12]),E=grid,F=grid,G=grid)

class Spatial(Layer):
    def __init__(self,mode,dim):
        super().__init__('D',dim)
        self.mode=mode
        if mode in 'EG':
            # The 224 px square is resized to 192 px, with a 32 px vertical border.
            yy,xx=torch.meshgrid(torch.arange(8),torch.arange(6),indexing='ij')
            self.register_buffer('centres',torch.stack([xx+.5,yy-.5],-1).reshape(48,2))
            self.local=nn.Sequential(nn.Linear(17*24,128),nn.GELU(),nn.Linear(128,128))
        if mode in 'FG':
            self.gate=nn.Sequential(nn.Linear(18,32),nn.GELU(),nn.Linear(32,1))
            nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        self.fixed=False
        self.omit_local=False
    def strength(self,x,z):
        q=torch.cat([(z[...,2]-.8)*3,x[...,135:136]],-1)
        return torch.sigmoid(self.gate(q).float())*2
    def forward(self,x,inputs):
        v,z=inputs
        a=self.stem(x)
        f=self.proj(v.flatten(3).transpose(-1,-2))
        grid=f.unflatten(2,(4,2,3,2)).mean((3,5))
        visual=self.mix(grid.flatten(2))
        if self.mode in 'EG' and not self.omit_local:
            delta=z[...,:2].unsqueeze(-2)*(6/224)-self.centres
            weights=torch.softmax(delta.square().sum(-1)*(-.5/.72**2),dim=-1)
            visual=visual+self.local((weights@f).flatten(2))
        if self.mode in 'FG' and not self.fixed:
            visual=visual*self.strength(x,z)
        a=a+visual
        for b,c in zip(self.blocks,self.conv):
            a=a+c(b(a).transpose(1,2)).transpose(1,2)
        y=self.head(a).float()
        return torch.cat([(y[:,:,:3]-y[:,0:1,:3])*.20,y[:,:,3:]],-1)

def model(mode,seed):
    ck=torch.load((H if mode=='D' else Q)/f'{mode}{seed}.pt',map_location='cpu',weights_only=True)
    net=Spatial(mode,ck['dim']);net.load_state_dict(ck['state'])
    return net.cuda().eval()

def selection(mode):
    directory=H if mode=='D' else Q
    return {s:min(r['rot'] for r in json.loads((directory/f'{mode}{s}.json').read_text())['history']) for s in SEEDS}

if __name__=='__main__':
    meta=json.loads((H/'meta.json').read_text())
    bank=load_tracks(meta)
    for seed in SEEDS:
        for m in 'EFG':
            if (Q/f'{m}{seed}.json').exists():continue
            train(m,seed,bank,meta,steps=1200,batch=24,factory=Spatial,destination=Q)
            torch.cuda.empty_cache()
