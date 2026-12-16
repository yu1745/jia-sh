"""End-to-end RGB to camera-relative rotation and normalized hip trajectory."""
from fit import *
from torch import nn
from torch.nn import functional as F
class Direct(Motion):
    def __init__(self):
        super().__init__(False)
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,36))
        self.path=nn.Linear(9,192)
        self.register_buffer('identity',torch.tensor([1.,0.,0.,0.,1.,0.]))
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
        z=z.transpose(1,2)
        for layer in self.layers:z=z+layer(z)
        out=self.head(z.transpose(1,2)).reshape(b,100,9)
        rot=out[...,3:]+self.identity
        p=out[...,:3]-out[:,:1,:3]
        return p/p.abs().amax(1,keepdim=True).clamp_min(.05),rot,hm
def six(r):return r[...,:2].transpose(-1,-2).flatten(-2)
@torch.no_grad()
def predict(m,x):
    m.eval()
    a,b,_=zip(*(m(t.float()/127.5-1) for t in x.split(8)))
    m.train()
    return torch.cat(a),ev.ortho(torch.cat(b))
def metrics(p,r,y,R):
    deg=ev.angle(r,R)
    e=ev.wrap(ev.euler(r)-ev.euler(R))
    d=(p-y).abs()
    return torch.cat([deg.mean(1,True),e.mean(1),d.mean(1),d.mean((1,2))[:,None],(deg>45).float().mean(1,True)*100],1)
def train(seed,x,u,alt,y,R,tokens=None):
    name=('direct' if tokens is None else 'aux')+str(seed)
    torch.manual_seed(seed)
    m=Direct().cuda()
    ck=torch.load(H/f'warmup{seed}.pt',map_location='cpu',weights_only=True)
    m.stem.load_state_dict(ck['stem']);m.heat.load_state_dict(ck['heat'])
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    params=list(m.parameters())
    if tokens is not None:
        aux=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96)).cuda()
        params+=list(aux.parameters())
        hidden=[]
        hook=m.head.register_forward_pre_hook(lambda module,args:hidden.append(args[0]) if module.training else None)
    opt=torch.optim.AdamW(params,lr=.001,fused=True,capturable=True)
    target=six(R)
    def step():
        idx=torch.randint(48,len(x),(8,),device='cuda')
        a=x[idx].float()/127.5-1
        a=a*(.8+.4*torch.rand(8,1,1,1,1,device='cuda'))+.2*torch.rand(8,1,1,1,1,device='cuda')-.1
        p,r,hm=m(a)
        gt=u[idx].reshape(-1,17,1,2)
        w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
        heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
        dp=p-y[idx]
        dr=r-target[idx]
        loss=dr.abs().mean()*2+dr.square().mean()+dp.abs().mean()+.19*heat+dp.diff(dim=1).abs().mean()+dr.diff(dim=1).abs().mean()
        if tokens is not None:
            loss=loss+2*(aux(hidden.pop())-tokens[idx]).abs().mean()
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
            print(seed,np.round(rows[-1],4),flush=True)
            if crit<best:
                best=crit;torch.save(dict(state=m.state_dict(),step=i,seed=seed),H/(name+'.pt'))
    if tokens is not None:hook.remove()
    m.load_state_dict(torch.load(H/(name+'.pt'),weights_only=True)['state'])
    p,r=predict(m,torch.cat([x[16:48],alt]))
    np.savez_compressed(H/(name+'.npz'),p=p.cpu().numpy(),r=r.cpu().numpy())
    with open(H/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow('step loss rot roll pitch yaw nx ny nz norm above45_pct score'.split());w.writerows(rows)
if __name__=='__main__':
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        (x,j,u),alt=dataset()
        _,p,R=labels(jobs)
        y=ev.normalize(p)
        tokens=None
        if 'aux' in sys.argv:
            with torch.no_grad():
                tokens=load('joint','cuda').eval().encode(j.reshape(len(x),25,-1))
        for seed in [551,907,177]:train(seed,x,u,alt,y,R,tokens)


