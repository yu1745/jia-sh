"""Continuous motion embeddings. Fit a linear autoencoder and probe frozen tokens."""
from evaluate import *
OUT=H/'embedding'
OUT.mkdir(exist_ok=True)
def features(j):
    c=center(j)
    x=(j-c.unsqueeze(-2)).reshape(len(j),-1,K*51)
    v=torch.diff(c,dim=1,prepend=c[:,:1])*30
    return x,v.reshape(len(j),-1,K*3)
def restore(x,v):
    c=v.reshape(len(v),-1,3).cumsum(1)/30
    return x.reshape(len(x),-1,17,3)+c.unsqueeze(2)
def tilt(j):
    u=j[:,:,5:7].mean(2)-j[:,:,11:13].mean(2)
    return torch.atan2(u[:,:,[0,2]].norm(dim=-1),u[:,:,1])
def synth(j,speed,bend,heading,stride):
    """B x >=180 x 17 x 3. Parameters are B-vectors. Heading in degrees."""
    t=speed[:,None]*torch.arange(T,device=j.device)
    i=t.long();b=torch.arange(len(j),device=j.device)[:,None]
    x=torch.lerp(j[b,i],j[b,i+1],(t-i)[:,:,None,None])
    hip=x[:,:,11:13].mean(2,keepdim=True)
    u=x[:,:,5:7].mean(2)-hip.squeeze(2)
    axis=F.normalize(torch.stack([u[:,:,2],torch.zeros_like(u[:,:,1]),-u[:,:,0]],-1),dim=-1).unsqueeze(2)
    a=tilt(x)
    delta=((a*bend[:,None]).clamp(max=math.pi-.001)-a)[:,:,None,None]
    z=x-hip
    upper=z[:,:,:11]
    cross=torch.linalg.cross(axis,upper)
    upper=upper+delta.sin()*cross+(1-delta.cos())*torch.linalg.cross(axis,cross)
    shift=hip-hip[:,:1]
    scale=torch.stack([stride,torch.ones_like(stride),stride],1)[:,None,None]
    return (torch.cat([upper,z[:,:,11:]],2)+shift*scale)@yaw(torch.deg2rad(heading))[:,None].transpose(-1,-2)
def params(n):
    a=torch.rand(4,n,device=dev)
    return .6+.9*a[0],.5+.75*a[1],360*a[2]-180,.65+.7*a[3]
def original(k):
    return split(bank([k])[0])[0]
def windows(j,L):
    return j[:len(j)//L*L].reshape(-1,L,17,3)
def fit(net,augment):
    # Accumulate training moments in double precision, without seeing validation or test clips.
    moment=torch.zeros(205,205,dtype=torch.float64,device=dev)
    def add(j):
        x=features(j)[0].flatten(0,1).double()
        y=F.pad(x,(0,1),value=1.)
        moment.addmm_(y.T,y)
    torch.manual_seed(781)
    for k in TRAIN:
        j=original(k)
        add(windows(j,120))
        if augment:
            for _ in range(10):
                starts=torch.randint(len(j)-179,(64,),device=dev)
                add(synth(j[starts[:,None]+torch.arange(180,device=dev)],*params(64)))
    mean=moment[:-1,-1]/moment[-1,-1]
    cov=moment[:-1,:-1]/moment[-1,-1]-mean[:,None]*mean[None]
    ev,U=torch.linalg.eigh(cov)
    W=U.flip(1)[:,:96].contiguous()
    # Frozen pose stream has zero mask on clean data. Fit the optimal ridge decoder.
    A=net.pose.weight.reshape(D,4,52)[:,:,:51].reshape(D,204).T.double()
    bias=(net.pose.bias+net.types[0]).double()
    C=A.T@cov
    dec=torch.linalg.solve(C@A+1e-10*torch.eye(D,device=dev),C)
    return dict(mean=mean.float(),basis=W.float(),decoder=dec.float(),offset=(mean@A+bias).float(),samples=int(moment[-1,-1]),train=TRAIN)
def encode(j,model):
    x,v=features(j)
    return (x-model['mean'])@model['basis'],v
def decode(z,v,model):
    return restore(z@model['basis'].T+model['mean'],v)
def frozen(j,net,m):
    x,v=features(j)
    mask=torch.zeros(j.shape[:2],dtype=torch.bool,device=j.device)
    a,b=net.tokens(x.reshape(len(j),-1,51),v.reshape(len(j),-1,3),mask).unbind(2)
    vel=(b-net.motion.bias-net.types[1])@torch.linalg.pinv(net.motion.weight.T)
    return restore((a-m['offset'])@m['decoder']+m['mean'],vel)
def axes6(j,net):
    x,v=features(j)
    p,a=net(x.reshape(len(j),-1,51),v.reshape(len(j),-1,3),torch.zeros(j.shape[:2],dtype=torch.bool,device=dev))
    return normed(p),ortho(a)
def measure(j,r,net,base):
    err=(r-j)
    dist=err.norm(dim=-1)*1000
    dp=err.diff(dim=1).norm(dim=-1)*30000
    t=tilt(j);h=tilt(r)
    p,a=axes6(r,net)
    moving=j.diff(dim=1).norm(dim=-1)*30
    return [float(v) for v in (dist.mean(),dist.quantile(.95),dist[:,:,[9,10]].mean(),dp.mean(),dp[moving>=1].mean(),torch.rad2deg((h-t).abs()).mean(),torch.rad2deg((h.max(1).values-t.max(1).values).abs()).mean(),angle(a,base[1]).mean(),(p-base[0]).abs().mean(),1-err.square().sum()/(j-center(j).unsqueeze(2)).square().sum())]
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net=load_net('gap_transformer')
    raw=fit(net,False);m=fit(net,True)
    torch.save(m,OUT/'continuous.pt')
    np.savez(OUT/'basis.npz',mean=m['mean'].cpu().numpy(),basis=m['basis'].cpu().numpy())
    print('training patches',m['samples'])
    for k in TRAIN+DEV+TEST:
        j=original(k);n=len(j)
        pad=(-n)%4
        seq=torch.cat([j,j[-1:].expand(pad,-1,-1)])[None]
        z,v=encode(seq,m)
        np.savez_compressed(OUT/f'{k}.npz',pose=z[0].cpu().numpy(),velocity=v[0].cpu().numpy(),frames=n,origin=center(seq)[0,0].cpu().numpy())
    rows=[]
    for group in ('original','random','fast','bend'):
        js=[]
        for k in TEST:
            j=original(k)
            if group=='original':js.append(windows(j,T));continue
            w=windows(j,180)
            torch.manual_seed(620+k)
            s,b,a,d=params(len(w))
            if group=='fast':s.fill_(1.5);b.fill_(1.);a.zero_();d.fill_(1.)
            if group=='bend':s.fill_(1.);b.fill_(1.25);a.zero_();d.fill_(1.)
            js.append(synth(w,s,b,a,d))
        j=torch.cat(js)
        j=j-center(j)[:,:1,None]
        base=axes6(j,net)
        x,v=features(j)
        for tag,r in [('mean4',restore(x.view(len(j),-1,4,51).mean(2,keepdim=True).expand(-1,-1,4,-1).reshape_as(x),v)),('old',frozen(j,net,m)),('raw96',decode(*encode(j,raw),raw)),('aug96',decode(*encode(j,m),m)),('aug32',restore(((x-m['mean'])@m['basis'][:,:32])@m['basis'][:,:32].T+m['mean'],v))]:
            row=[group,tag,len(j)*120,*measure(j,r,net,base)]
            assert np.isfinite(row[2:]).all()
            rows.append(row);print(group,tag,np.round(row[3:],5),flush=True)
    with open(OUT/'scores.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('set model frames joint_mm p95_mm hands_mm velocity_mm_s fast_velocity_mm_s tilt_deg peak_tilt_deg six_rotation_change_deg six_norm_change relative_energy_retained'.split())
        writer.writerows(rows)
if __name__=='__main__':main()

