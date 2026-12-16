"""Pure motion experiment, canonical 17-joint VMD coordinates, 30 Hz."""
from pathlib import Path
import numpy as np,torch,csv,time,math,json
from torch import nn
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent
O=H.parent; W=O.parent/'work/motion'
TRAIN=[1,3,4,5,6,7,8,9,10]; DEV=[11]; TEST=[12,15]
T=120;K=4;D=96
dev='cuda' if torch.cuda.is_available() else 'cpu'
def bank(ids):
    data=[];starts=[];n=0
    for k in ids:
        a=np.load(O/f'labels/{k}.npz')
        j=np.fromfile(W/f'{k}.bin','<f4').reshape(-1,17,3)
        p=a['position']*.105
        R=Rotation.from_quat(a['rotation_xyzw']).as_matrix()
        assert len(j)==len(R) and np.isfinite(j).all()
        data.append(np.c_[j.reshape(len(j),51),p,R.reshape(-1,9)])
        starts.extend(range(n,n+len(j)-T+1));n+=len(j)
    return torch.tensor(np.concatenate(data),dtype=torch.float32,device=dev),torch.tensor(starts,device=dev)
def ortho(x):
    a=F.normalize(x[...,:3],dim=-1)
    c=F.normalize(torch.linalg.cross(a,x[...,3:]),dim=-1)
    return torch.stack((a,torch.linalg.cross(c,a),c),-1)
def six(R):return R[...,:2].transpose(-1,-2).flatten(-2)
def split(x):return x[...,:51].unflatten(-1,(17,3)),x[...,51:54],x[...,54:].unflatten(-1,(3,3))
def yaw(a):
    s,c=a.sin(),a.cos();o=torch.zeros_like(a);l=torch.ones_like(a)
    return torch.stack([c,o,s,o,l,o,-s,o,c],-1).unflatten(-1,(3,3))
def facing(R):return torch.atan2(R[...,0,2],R[...,2,2])
def center(x):return (x[...,5:7,:].mean(-2)+x[...,11:13,:].mean(-2))*.5
def normed(x):
    p=x-x[:,:1]
    return p/p.abs().amax(1,keepdim=True).clamp_min(.01)
def batch(ds,B,splice=True):
    data,starts=ds
    idx=starts[torch.randint(len(starts),(2*B,),device=dev)]
    t=torch.arange(T,device=dev)
    j,p,r=split(data[idx[:,None]+t])
    body=j-j[:,:,11:13].mean(2,keepdim=True)
    p=p-p[:,:1]
    a=torch.rand(B,device=dev)*6.283185
    # Match the second clip to the first in heading and position at the seam.
    b=a+facing(r[:B,T//2])-facing(r[B:,T//2])
    A=yaw(torch.cat([a,b]))[:,None]
    body=body@A.transpose(-1,-2)
    p=(A@p.unsqueeze(-1)).squeeze(-1)
    r=A@r
    delta=p[:B,T//2:T//2+1]-p[B:,T//2:T//2+1]
    u=((t-52)/16).clamp(0,1)
    u=(u*u*(3-2*u))[None,:,None]*(torch.rand(B,1,1,device=dev)<(.5 if splice else 0))
    p=torch.lerp(p[:B],p[B:]+delta,u)
    body=torch.lerp(body[:B],body[B:],u.unsqueeze(-1))
    R=ortho(torch.lerp(six(r[:B]),six(r[B:]),u))
    return body+p.unsqueeze(2),p,R
def observe(j,noise,missing):
    B,L=j.shape[:2]
    x=j+torch.randn_like(j)*noise
    mask=missing[:,:,None,None]
    c=center(x)
    # Pose stream sees no global joint positions. Motion stream gets torso increments only.
    local=(x-c.unsqueeze(2)).flatten(2)
    velocity=torch.diff(c,dim=1,prepend=c[:,:1])*30
    return (local*(~mask.squeeze(-1)),velocity,missing)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D)
        self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
    def forward(self,x):
        q,k,v=self.qkv(self.norm(x)).view(len(x),-1,3,4,D//4).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k,v)
        x=x+self.out(y.transpose(1,2).flatten(2))
        return x+self.ff(x)
class TokenNet(nn.Module):
    def __init__(self,temporal=True):
        super().__init__()
        self.pose=nn.Linear(K*52,D)
        self.motion=nn.Linear(K*3,D)
        self.time=nn.Parameter(torch.randn(1,T//K,D)*.02)
        self.types=nn.Parameter(torch.randn(2,D)*.02)
        self.temporal=temporal
        self.blocks=nn.Sequential(*[Block() if temporal else nn.Sequential(nn.LayerNorm(2*D),nn.Linear(2*D,2*D),nn.GELU(),nn.Linear(2*D,2*D)) for _ in range(3)])
        self.head=nn.Sequential(nn.LayerNorm(2*D),nn.Linear(2*D,D),nn.GELU(),nn.Linear(D,K*9))
    def tokens(self,local,velocity,missing):
        a=self.pose(torch.cat((local,missing.unsqueeze(-1).float()),-1).reshape(len(local),-1,K*52))
        b=self.motion(velocity.reshape(len(local),-1,K*3))
        return torch.stack((a,b),2)+self.types
    def forward(self,local,velocity,missing):
        t=self.tokens(local,velocity,missing)
        if self.temporal:
            x=self.blocks((t+self.time.unsqueeze(2)).flatten(1,2)).unflatten(1,(-1,2)).flatten(2)
        else:
            x=t.flatten(2)
            for block in self.blocks:x=x+block(x)
        pred=self.head(x).reshape(len(x),-1,9)
        # Reconstruct a trajectory from centroid increments and a learned pelvis offset.
        p=velocity.cumsum(1)/30+pred[:,:,6:]*.1
        return p-p[:,:1],pred[:,:,:6]
def geometry(local,velocity,missing):
    z=local.unflatten(-1,(17,3))
    hip=z[:,:,11:13].mean(2)
    up=z[:,:,5:7].mean(2)-hip
    side=.4*F.normalize(z[:,:,11]-z[:,:,12],dim=-1)+.6*F.normalize(z[:,:,5]-z[:,:,6],dim=-1)
    p=velocity.cumsum(1)/30+hip
    R=ortho(torch.cat([side,up],-1))
    if missing.any():
        i=torch.arange(len(p[0]),device=dev)[None].expand(len(p),-1)
        prev=i.masked_fill(missing,0).cummax(1).values
        nex=i.masked_fill(missing,len(p[0])-1).flip(1).cummin(1).values.flip(1)
        u=((i-prev)/(nex-prev).clamp_min(1)).unsqueeze(-1)
        b=torch.arange(len(p),device=dev)[:,None]
        p=torch.lerp(p[b,prev],p[b,nex],u)
        R=ortho(torch.lerp(six(R[b,prev]),six(R[b,nex]),u))
    return p-p[:,:1],R
def angle(R,A):
    return torch.rad2deg(torch.acos((((R*A).sum((-2,-1))-1)/2).clamp(-1,1)))
def train(ds,temporal,steps=6000):
    torch.manual_seed(397)
    model=TokenNet(temporal).to(dev)
    name='transformer' if temporal else 'patch_mlp'
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.02,fused=dev=='cuda',capturable=dev=='cuda')
    B=32
    def step():
        opt.zero_grad(set_to_none=True)
        j,p,r=batch(ds,B)
        mask=(torch.rand(B,T//K,device=dev)<.15).repeat_interleave(K,1)
        inputs=observe(j,torch.rand(B,1,1,1,device=dev)*.022,mask)
        q,a=model(*inputs)
        dr=a-six(r);dp=q-p
        loss=dr.abs().mean()*2+dp.abs().mean()*4+.45*dr.diff(dim=1).abs().mean()+.2*(normed(q)-normed(p)).abs().mean()+2*dp.diff(dim=1).abs().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        return loss.detach()
    torch.manual_seed(189)
    for _ in range(10):loss=step()
    if dev=='cuda':
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    start=time.perf_counter();log=[]
    best=float('inf')
    for i in range(11,steps+1):
        if dev=='cuda':g.replay()
        else:loss=step()
        if i%600==0 or i==50:
            with torch.no_grad(),torch.random.fork_rng():
                j,p,R=fixed(11);torch.manual_seed(911)
                mask=torch.zeros(j.shape[:2],dtype=torch.bool,device=dev);mask[:,48:60]=True
                q,a=model(*observe(j,.012,mask))
                e=angle(ortho(a),R).mean().item()
                m=(normed(q)-normed(p)).abs().mean().item()
                row=[name,i,loss.item(),e,m]
                print(row,round(time.perf_counter()-start,1),flush=True);log.append(row)
                if e+30*m<best:
                    best=e+30*m
                    torch.save(dict(model=model.state_dict(),step=i,train=TRAIN,dev=DEV),H/(name+'.pt'))
    return log
def fixed(k):
    x=bank([k])[0]
    return split(x[:len(x)//T*T].view(-1,T,x.shape[-1]))
if __name__=='__main__':
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds=bank(TRAIN)
    from contextlib import nullcontext
    with (torch.cuda.stream(torch.cuda.Stream()) if dev=='cuda' else nullcontext()):
        log=train(ds,False)+train(ds,True)
    with open(H/'loss.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['model','step','loss_batch','dev_rotation_deg','dev_norm_xyz_mae']);w.writerows(log)

