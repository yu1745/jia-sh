from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'torso'))
from direct import *
import math
class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,192))
    def forward(self,x): return x+self.net(x)
def thick(size):
    return nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.SiLU(),Residual(),nn.LayerNorm(192),nn.Linear(192,size))
class Split(nn.Module):
    def __init__(self):
        super().__init__()
        self.position=thick(12)
        self.rotation=thick(24)
    def forward(self,x):
        return torch.cat([self.position(x).unflatten(-1,(4,3)),self.rotation(x).unflatten(-1,(4,6))],-1).flatten(-2)
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos=nn.Parameter(torch.randn(1,25,192)*.02)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(192,6,384,.1,'gelu',batch_first=True,norm_first=True) for _ in range(4))
        self.norm=nn.LayerNorm(192)
    def forward(self,x):
        x=x+self.pos
        for block in self.blocks:x=block(x)
        return self.norm(x)
class Model(Direct):
    def __init__(self,mode):
        super().__init__()
        if mode in ('C','D'):
            del self.layers
            self.temporal=Attention()
        if mode=='B':self.head=thick(36)
        if mode=='D':self.head=Split()
    def forward(self,x):
        b=len(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.stem(x.flatten(0,1).permute(0,3,1,2))
            hm=self.heat(a).flatten(2).float()
            v=self.visual(a).reshape(b,25,96).float()
        mask=hm.softmax(-1)
        u=(mask@self.grid).reshape(b,25,17,2)
        feats=self.localfeat(mask@a.flatten(2).transpose(1,2).float())
        hip=u[:,:,11:13].mean(2)
        sh=u[:,:,5:7].mean(2)
        tr=torch.cat([hip,sh,(sh-hip).mul(self.plane).norm(dim=-1,keepdim=True),
                      u[:,:,15:17,1].mean(2,True),u[:,:,0,1:]],-1)
        # Preserve absolute image coordinates, motion from first block, and apparent size.
        key=torch.cat([(hip-.5)*3,(tr-tr[:,:1])*10],-1)
        z=self.proj(torch.cat((((u-hip.unsqueeze(2))*self.plane*3).flatten(2),feats.reshape(b,25,-1),v),-1))+self.path(key)
        if hasattr(self,'temporal'):
            z=self.temporal(z)
        else:
            z=z.transpose(1,2)
            for layer in self.layers:z=z+layer(z)
            z=z.transpose(1,2)
        out=self.head(z).reshape(b,100,9)
        rot=out[...,3:]+self.identity
        p=out[...,:3]-out[:,:1,:3]
        return p/p.abs().amax(1,keepdim=True).clamp_min(.05),rot,hm
def train(seed,x,u,alt,y,R,mode):
    name=mode+str(seed)
    torch.manual_seed(seed)
    m=Model(mode).cuda()
    count=sum(p.numel() for p in m.parameters())
    print(name,count,flush=True)
    stream=torch.Generator(device='cuda').manual_seed(seed+5000)
    # Dataset order and photometric augmentation do not depend on network dropout.
    indices=torch.randint(48,len(x),(1200,8),generator=stream,device='cuda')
    jitter=torch.rand(1200,2,8,1,1,1,1,device='cuda',generator=stream)
    cursor=torch.zeros(1,device='cuda',dtype=torch.long)
    ck=torch.load(H/f'warmup{seed}.pt',map_location='cpu',weights_only=True)
    m.stem.load_state_dict(ck['stem']);m.heat.load_state_dict(ck['heat'])
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    params=list(m.parameters())
    opt=torch.optim.AdamW(params,lr=.001,fused=True,capturable=True)
    target=six(R)
    def step():
        idx=indices.index_select(0,cursor)[0]
        contrast,bias=jitter.index_select(0,cursor)[0].unbind()
        cursor.add_(1)
        a=x[idx].float()/127.5-1
        a=a*(.8+.4*contrast)+.2*bias-.1
        p,r,hm=m(a)
        gt=u[idx].reshape(-1,17,1,2)
        w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
        heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
        dp=p-y[idx]
        dr=r-target[idx]
        loss=dr.abs().mean()*2+dr.square().mean()+dp.abs().mean()+.19*heat+dp.diff(dim=1).abs().mean()+dr.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(params,2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    best=float('inf');rows=[]
    for i in range(13,1201):
        g.replay()
        if i%200==0 or i==50:
            z=metrics(*predict(m,x[:16]),y[:16],R[:16]).mean(0).tolist()
            crit=z[0]/20+z[7]/.2
            rows.append([i,loss.item(),*z,crit])
            print(name,i,round(crit,4),flush=True)
            if crit<best:
                best=crit;torch.save(dict(state=m.state_dict(),step=i,seed=seed,params=count,mode=mode),ROOT/(name+'.pt'))
    assert cursor.item()==1200
    m.load_state_dict(torch.load(ROOT/(name+'.pt'),weights_only=True)['state'])
    p,r=predict(m,torch.cat([x[16:48],alt]))
    np.savez_compressed(ROOT/(name+'.npz'),p=p.cpu().numpy(),r=r.cpu().numpy())
    with open(ROOT/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow('step loss rot roll pitch yaw nx ny nz norm above45_pct score'.split());w.writerows(rows)

if __name__=='__main__':
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        (x,j,u),alt=dataset()
        _,p,R=labels(jobs)
        y=ev.normalize(p)
        for seed in [551,907,177]:
            for mode in sys.argv[1:] or list('ABCD'):
                if not (ROOT/f'{mode}{seed}.csv').exists():
                    train(seed,x,u,alt,y,R,mode)
