"""Randomly sequence VMD-derived clips or infer offline on a 17-point 3D track."""
from evaluate import *
import sys,argparse
sys.path.insert(0,str(O))
from vmd6 import displacement
def compose(seed,n=8):
    rng=np.random.default_rng(seed)
    trace=[];L=136;fade=16
    for i,k in enumerate(rng.permutation(TRAIN)[:n]):
        source=bank([int(k)])[0]
        f=int(rng.integers(len(source)-L))
        j,p,r=split(source[f:f+L])
        local=j-j[:,11:13].mean(1,keepdim=True)
        a=(facing(A[-fade//2]) if i else torch.zeros((),device=dev))-facing(r[fade//2])
        rot=yaw(a)
        r=rot@r
        p=(p-p[fade//2])@rot.T
        local=local@rot.T
        trace.append(dict(id=int(k),source_frame=f,start=120*i,length=L))
        if not i:
            P=p;A=r;J=local
            continue
        p=p+P[-fade//2]
        u=torch.linspace(0,1,fade,device=dev)[:,None]
        u=u*u*(3-2*u)
        def join(x,y,alpha):
            return torch.cat([x[:-fade],torch.lerp(x[-fade:],y[:fade],alpha),y[fade:]])
        P=join(P,p,u);J=join(J,local,u.unsqueeze(2))
        A=ortho(join(six(A),six(r),u))
    P=P-P[0]
    return J+P.unsqueeze(1),P,A,trace
def ros(p,r):
    x,y,z=p.T
    pitch=np.arcsin(np.clip(r[:,1,2],-1,1))
    roll=np.arctan2(r[:,1,0],r[:,1,1])
    yaw=-np.arctan2(r[:,0,2],r[:,2,2])
    return np.c_[-z,x,y,np.rad2deg(np.unwrap(np.c_[roll,pitch,yaw],axis=0))]
@torch.no_grad()
def track(j,missing,kind='gap_transformer'):
    n=len(j)
    assert n>=T
    ix=torch.arange(n,device=dev).unfold(0,T,40)
    if (n-T)%40:ix=torch.cat([ix,torch.arange(n-T,n,device=dev)[None]])
    m=load_net(kind)
    weights=torch.hann_window(T+2,periodic=False,device=dev)[1:-1]
    result=torch.zeros(n,10,device=dev)
    for indices in ix.split(96):
        obs=observe(j[indices],0.,missing[indices])
        obs=fill(obs) if kind=='gap_transformer' else obs
        # The offset is measured in each window's input centroid coordinate system.
        loc,vel,mask=obs
        z=m.tokens(*obs)
        z=m.blocks((z+m.time.unsqueeze(2)).flatten(1,2)).unflatten(1,(-1,2)).flatten(2)
        out=m.head(z).reshape(len(indices),-1,9)
        out=torch.cat([out,torch.ones_like(out[:,:,:1])],2)*weights[None,:,None]
        result.index_add_(0,indices.flatten(),out.flatten(0,1))
    result=result[:,:9]/result[:,9:]
    p=center(j)+result[:,6:]*.1
    return p-p[0],ortho(result[:,:6])
def export(p,r):
    a=ros(p.cpu().numpy()/.105,r.cpu().numpy())
    norm=displacement(a[:,:3])
    return np.c_[a,norm['position_norm'],norm['position_return']]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=128)
    ap.add_argument('--id',type=int,choices=TRAIN+TEST+DEV)
    args=ap.parse_args();torch.manual_seed(127);torch.set_num_threads(3)
    if args.id is None:
        j,p,r,log=compose(args.seed);name='mix'
    else:
        j,p,r=split(bank([args.id])[0]);p=p-p[0];name=f'vmd_{args.id}';log=[]
    mask=torch.zeros(len(j),dtype=torch.bool,device=dev)
    if name=='mix':
        for t in (64,260,428,656,824):mask[t:t+12]=True
        j=j+torch.randn_like(j)*.012
    q,a=track(j,mask)
    truth,pred=export(p,r),export(q,a)
    pred[:,3:6]+=360*np.round((truth[0,3:6]-pred[0,3:6])/360)
    cols='x y z roll pitch yaw nx ny nz rx ry rz'.split()
    out=np.c_[np.arange(len(j)),np.arange(len(j))/30,mask.cpu(),truth,pred]
    assert np.isfinite(out).all()
    np.savetxt(H/f'{name}.csv',out,delimiter=',',header='frame,time_s,pose_mask,'+','.join(key+'_'+c for key in ('ref','pred') for c in cols),comments='',fmt='%.7f')
    print(name,len(j),angle(a,r).mean().item(),abs(truth[:,6:9]-pred[:,6:9]).mean())
    if log:
        (H/'mix.json').write_text(json.dumps(log,indent=2))
        np.savez(W/'demo.npz',j=j.cpu().numpy(),mask=mask.cpu().numpy(),err=angle(a,r).cpu().numpy(),truth=truth,pred=pred)
