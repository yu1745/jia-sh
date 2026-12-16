"""Rendered RTMPose + DINO to frozen motion v2 and camera-space pelvis."""
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/d) for d in ['motion','motion/nonlinear','training']]
import multiview as mv
from motion import *
from codec import load
from evaluate import load_net
W=mv.W
H=Path(__file__).resolve().parent
def read(k,j,v,style=False):
    a=np.load(W/('held' if style==2 else 'vis1' if style or k==12 else 'multi')/f'{k}_{j}_{v}.npz')
    f=a['frames'];z=a['z']
    assert np.all(np.diff(f)==4)
    x=mv.dt.ray(z[:,:,:2],a['xy'][:,34:37])
    th=float(a['theta']);c,s=np.cos(th),np.sin(th)
    M=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    joint=np.fromfile(W/f'motion/{k}.bin','f').reshape(-1,17,3)
    y=joint[f[:,None]+np.arange(4)]@M.T+[0,-1.05,float(a['distance'])]
    _,r=mv.target(k,f,th)
    return x,z[:,:,2],a['features'],y.reshape(100,17,3),r
def dataset(rows):
    return [torch.tensor(np.stack(t),device=dev,dtype=torch.float32) for t in zip(*(read(*a) for a in rows))]
def hip(j):return j[:,:,11:13].mean(2)
def token(j):
    return codec.encode((j-center(j).unsqueeze(2)).reshape(len(j),-1,204))
def forward(m,x,s,v):
    y,h,l,_=m(x,s,v)
    depth=(.47+.1*y[:,:,98:99])/l
    xy=(h+l*y[:,:,96:98]*.1)*depth
    return y[:,:,:96],torch.cat([xy,depth],2)
def build():
    m=mv.Multi()
    m.head[-1]=nn.Linear(128,99)
    return m.to(dev)
@torch.no_grad()
def score(m,data,use):
    m.eval()
    x,s,v,j,r=data
    z,p=forward(m,x,s,v if use else None)
    a=codec.decode(z).reshape(len(x),100,17,3)
    b=j-center(j).unsqueeze(2)
    err=(a-b).norm(dim=-1)*1000
    q=hip(j)[:,::4]
    delta=(p-p[:,:1])-(q-q[:,:1])
    # Interpolate camera pelvis at 30 Hz, hold final sample, pad to 120 for frozen head.
    ix=torch.arange(100,device=dev)
    path=torch.lerp(p[:,ix//4],p[:,(ix//4+1).clamp(max=24)],(ix%4)[None,:,None]/4)
    pred=a+(path-hip(a)).unsqueeze(2)
    def rot(y):
        y=torch.cat([y,y[:,-1:].expand(-1,20,-1,-1)],1)
        _,u=head(*observe(y,0.,torch.zeros(y.shape[:2],dtype=torch.bool,device=dev)))
        return angle(ortho(u[:,0:100:4]),r).mean()
    m.train()
    return [float(t) for t in [err.mean(),err.quantile(.95),(z-token(j)).abs().mean(),rot(pred),rot(j),*(delta.abs().mean((0,1))*1000)]]
def train(name,data,val,use,steps=1600):
    torch.manual_seed(551)
    m=build()
    opt=torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.02,fused=True,capturable=True)
    label=token(data[3]);q=hip(data[3])[:,::4]
    def step():
        idx=torch.randint(len(q),(16,),device=dev)
        x,s=data[0][idx],data[1][idx]
        z,p=forward(m,x+torch.randn_like(x)*.00035,s+torch.randn_like(s)*.02,data[2][idx] if use else None)
        dz=z-label[idx];dp=p-q[idx]
        loss=dz.abs().mean()*6+dz.diff(dim=1).abs().mean()+dp.abs().mean()+.5*dp.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        return loss.detach()
    for _ in range(10):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    best=float('inf')
    for i in range(11,steps+1):
        g.replay()
        if i%200==0:
            with torch.random.fork_rng():
                row=score(m,val,use)
            history.append([name,i,loss.item(),*row])
            print(name,i,round(row[0],2),round(row[3],2),flush=True)
            if row[0]<best:
                best=row[0]
                torch.save(m.state_dict(),H/f'{name}.pt')
    m.load_state_dict(torch.load(H/f'{name}.pt',weights_only=True))
    return m
if __name__=='__main__':
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        codec=load('joint',dev).requires_grad_(False)
        head=load_net('gap_transformer').requires_grad_(False)
        base=[(k,i,v) for k in TRAIN for i in range(8) for v in (0,1)]
        aug=[(k,i,1,True) for k in TRAIN for i in range(4)]
        data=dataset(base);extra=dataset(aug)
        both=[torch.cat([a,b]) for a,b in zip(data,extra)]
        val=dataset([(11,i,v) for i in range(8) for v in (0,1)])
        tests={f'{k}_{style}':dataset([(k,i,int(style),bool(style)) for i in range(4 if k==1 else 0,8)]) for k in [1,12] for style in [0,1]}
        history=[];rows=[]
        for name,use,ds in [('pose',False,data),('fusion',True,data),('augmented',True,both)]:
            m=train(name,ds,val,use)
            for key,d in tests.items():
                scores=score(m,d,use)
                assert np.isfinite(scores).all()
                rows.append([name,key,*scores])
                print(name,key,np.round(scores,3),flush=True)
        for file,cols,values in [('loss','model step batch_loss',history),('metrics','model test',rows)]:
            with open(H/(file+'.csv'),'w',newline='') as f:
                w=csv.writer(f);w.writerow((cols+' joint_mm p95_mm token_mae rotation_deg oracle_deg dx_mm dy_mm dz_mm').split());w.writerows(values)


