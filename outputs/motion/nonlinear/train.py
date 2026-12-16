from codec import *
import sys
sys.path.insert(0,str(HERE.parent))
from embedding import *
BATCH=96
def pair(source):
    n=len(source)
    s,b,a,d=params(2*n)
    # Both views have the same midpoint but independently sampled speeds.
    t=89.5+s[:,None]*(torch.arange(48,device=dev)-23.5)
    i=t.long();rows=(torch.arange(2*n,device=dev)%n)[:,None]
    x=torch.lerp(source[rows,i],source[rows,i+1],(t-i)[:,:,None,None])
    hip=x[:,:,11:13].mean(2,keepdim=True)
    u=x[:,:,5:7].mean(2)-hip.squeeze(2)
    axis=F.normalize(torch.stack([u[:,:,2],torch.zeros_like(u[:,:,1]),-u[:,:,0]],-1),dim=-1).unsqueeze(2)
    delta=(torch.atan2(u[:,:,::2].norm(dim=-1),u[:,:,1])*(b[:,None]-1))[:,:,None,None]
    z=x-hip;upper=z[:,:,:11]
    cross=torch.linalg.cross(axis,upper)
    upper=upper+delta.sin()*cross+(1-delta.cos())*torch.linalg.cross(axis,cross)
    shift=hip-hip[:,:1]
    scale=torch.stack([d,torch.ones_like(d),d],1)[:,None,None]
    return (torch.cat([upper,z[:,:,11:]],2)+shift*scale)@yaw(torch.deg2rad(a))[:,None].transpose(-1,-2)
def train(joint,steps=6000):
    torch.manual_seed(321)
    name='joint' if joint else 'recon'
    m=Codec().to(dev)
    init=np.load(OUT/'basis.npz')
    m.mean.copy_(torch.tensor(init['mean']));m.basis.copy_(torch.tensor(init['basis']))
    seq=[original(k) for k in TRAIN]
    starts=[];n=0
    for j in seq:
        starts.extend(range(n,n+len(j)-179));n+=len(j)
    starts=torch.tensor(starts,device=dev);seq=torch.cat(seq)
    val=pair(windows(original(11),180))
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True,capturable=True)
    def step():
        opt.zero_grad(set_to_none=True)
        s=starts[torch.randint(len(starts),(BATCH,),device=dev)]
        j=pair(seq[s[:,None]+torch.arange(180,device=dev)])
        x,v=features(j)
        z=m.encode(x)
        err=(m.decode(z)-x).reshape(len(j),48,51)*1000
        loss=err.abs().mean()+.45*err.diff(dim=1).abs().mean()
        if joint:
            a,b=m.descriptor(z).chunk(2)
            score=a@b.T/.075
            target=torch.arange(BATCH,device=dev)
            ce=.5*(F.cross_entropy(score,target)+F.cross_entropy(score.T,target))
            loss=loss+.25*ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(10):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    rows=[]
    for i in range(11,steps+1):
        g.replay()
        if i%500==0 or i==50:
            with torch.no_grad():
                x,v=features(val)
                z=m.encode(x)
                e=(m.decode(z)-x).reshape(-1,3).norm(dim=-1).mean()*1000
                a,b=m.descriptor(z).chunk(2)
                acc=((a@b.T).argmax(1)==torch.arange(len(a),device=dev)).float().mean()
                row=[name,i,loss.item(),e.item(),acc.item() if joint else None]
                print(row,flush=True);rows.append(row)
    torch.save(m.state_dict(),HERE/(name+'.pt'))
    return rows
if __name__=='__main__':
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        rows=train(False)+train(True)
    with open(HERE/'loss.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['model','step','loss_batch','dev_joint_mm','dev_pair_top1']);w.writerows(rows)

