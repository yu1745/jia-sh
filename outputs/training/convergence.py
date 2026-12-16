"""Fixed-split diagnostics, independent of production weights. No checkpoint selection."""
from multiview import *
from visual_depth import VisualDepth
import json
torch.set_float32_matmul_precision('high')
torch.set_num_threads(3)
def stack(rows):
    return [torch.tensor(np.stack(x),dtype=torch.float32,device=DEVICE) for x in zip(*rows)]
def videos():
    for path in sorted((W/'test15').glob('*.npz')):
        f,v=map(int,path.stem.split('_'));a=np.load(path)
        u=np.array(json.loads(path.with_suffix('.json').read_text()))
        z=a['points'];R=target(15,np.arange(f,f+180),v*np.pi/2)[1]
        data=dt.ray(z[:,:,:2],a['box']),z[:,:,2],(u[:,:34].reshape(-1,17,2)-.5)*[dt.FOV,-dt.FOV],R[:,:,:2].transpose(0,2,1).reshape(-1,6),u[:,-1:],np.load(path.with_suffix('.npy'))
        for i in [0,80]:yield tuple(x[i:i+100:4] for x in data)
@torch.no_grad()
def check(model,kind,ds):
    x,s,gt,r,d,v=ds
    if kind=='depth':
        y=model(x,s,v,1.)
        e=y-d
        centered=(e-e.mean(1,keepdim=True)).abs().mean()
        speed=e.diff(dim=1).abs().mean()
        loss=.35*e.abs().mean()+centered+1.2*speed+.45*(e[:,6:]-e[:,:-6]).abs().mean()+.25*(y.std(1)-d.std(1)).abs().mean()
        err=(e-e[:,:1]).abs().mean()/.105
    else:
        use=True
        y,h,l,aux=model(x,s,v)
        t=(gt-h.unsqueeze(2))/l.unsqueeze(2)
        center=t[:,:,11:13].mean(2)
        dr=y[:,:,:6]-r
        dc=y[:,:,6:8]-center*10
        e=(.48+y[:,:,8:9]*.1)/l-d
        de=e-e.mean(1,keepdim=True)
        loss=dr.abs().mean()*2+.36*dc.abs().mean()+.36*e.abs().mean()+.39*de.abs().mean()+.15*e.diff(dim=1).abs().mean()+.20*(y[:,:,9:]-t.flatten(2)).abs().mean()+.4*dr.diff(dim=1).abs().mean()
        if use:loss=loss+.25*(aux-r).abs().mean()

        R=dt.rotation(y[:,:,:6]);T=dt.rotation(r)
        err=torch.rad2deg(torch.acos((((R*T).sum((-2,-1))-1)/2).clamp(-1,1))).mean()
    return [loss.item(),err.item()]
def report(model,kind,step,sets,losses):
    model.eval()
    row=[kind,step,np.mean(losses) if losses else '',*[v for ds in sets for v in check(model,kind,ds)]]
    print(kind,step,*[round(x,5) for x in row[3:]],flush=True)
    with open(HERE/'convergence.csv','a',newline='') as h:csv.writer(h).writerow(row)
    model.train()
def rotation_trial(ds,kind,steps,continuation):
    torch.manual_seed(427)
    use=True
    m=(load('fusion') if continuation else Multi()).to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=.00016 if continuation else .0017,weight_decay=.02,fused=DEVICE=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    B=16
    sets=[ds,val11,val15];buf=[]
    base=1250 if continuation else 0
    report(m,kind,base,sets,buf)
    for step in range(steps):
        ix=torch.randint(len(ds[0]),(B,),device=DEVICE)
        x,s,gt,r,d=[a[ix] for a in ds[:5]]
        v=ds[-1][ix] if use else None
        off=(torch.rand(B,1,1,2,device=DEVICE)-.5)*.032
        x=x+off+torch.randn_like(x)*.00032;gt=gt+off
        s=s+torch.randn_like(s)*.02
        y,h,l,aux=m(x,s,v)
        t=(gt-h.unsqueeze(2))/l.unsqueeze(2)
        center=t[:,:,11:13].mean(2)
        dr=y[:,:,:6]-r
        dc=y[:,:,6:8]-center*10
        e=(.48+y[:,:,8:9]*.1)/l-d
        de=e-e.mean(1,keepdim=True)
        loss=dr.abs().mean()*2+.36*dc.abs().mean()+.36*e.abs().mean()+.39*de.abs().mean()+.15*e.diff(dim=1).abs().mean()+.20*(y[:,:,9:]-t.flatten(2)).abs().mean()+.4*dr.diff(dim=1).abs().mean()
        if use:loss=loss+.25*(aux-r).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()

        buf.append(loss.detach())
        if (step+1)%250==0:
            report(m,kind,base+step+1,sets,[torch.stack(buf).mean().item()]);buf=[]
    torch.save(m.state_dict(),W/(kind+'_audit.pt'))
def depth_trial(steps):
    torch.manual_seed(810)
    X,S,_,_,D,V=full
    for k in (1,3):
        for aug in (False,True):
            x,s,_,_,d=dt.sample(k,aug)
            n=len(x)//25*25
            X,S,D=[torch.cat([a,b[:n].reshape(-1,25,*b.shape[1:])]) for a,b in zip((X,S,D),(x,s,d))]

    m=VisualDepth().to(DEVICE)
    m.load_state_dict(torch.load(HERE/'depth_visual.pt',map_location=DEVICE,weights_only=True))
    opt=torch.optim.AdamW(m.parameters(),lr=.00016,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    sets=[full,val11,val15];buf=[]
    report(m,'depth',1200,sets,[])
    B,T=32,25
    def rand():return torch.rand(B,1,1,device=DEVICE)*2-1
    t=torch.linspace(-1,1,T,device=DEVICE)[None,:,None]
    log=[]
    for step in range(steps):
        ix=torch.cat([torch.randint(len(V),(B//2,),device=DEVICE),torch.randint(len(V),len(X),(B//2,),device=DEVICE)])
        x,s,d=X[ix],S[ix],D[ix]
        # Weak perspective augmentation: preserve motion, vary distance and add approach/recession.
        target=d+rand()*1.25+rand()**5*1.1*t+rand()**5*.42*torch.sin(t*4+rand()*3)
        x=x*(d/target).unsqueeze(-1)
        x=x+torch.cat([rand()*.05,rand()*.004],-1).unsqueeze(2)+torch.randn_like(x)*.00055
        s=s+torch.randn_like(s)*.025
        v=V[ix[:B//2]]
        mask=(torch.rand(B//2,1,1,device=DEVICE)>.12).float()
        mask=F.pad(mask,(0,0,0,0,0,B//2))
        v=torch.cat([v,torch.zeros_like(v)])
        opt.zero_grad(set_to_none=True)
        seed=step+927

        torch.manual_seed(seed)
        y=m(x,s,v,mask)
        e=y-target
        centered=(e-e.mean(1,keepdim=True)).abs().mean()
        speed=e.diff(dim=1).abs().mean()
        loss=.35*e.abs().mean()+centered+1.2*speed+.45*(e[:,6:]-e[:,:-6]).abs().mean()+.25*(y.std(1)-target.std(1)).abs().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        buf.append(loss.detach())
        if (step+1)%200==0:
            report(m,'depth',1200+step+1,sets,[torch.stack(buf).mean().item()]);buf=[]
    torch.save(m.state_dict(),W/'depth_audit.pt')
if __name__=='__main__':
    full=dataset()
    val11=stack([read(11,j,v) for j in range(8) for v in (0,1)])
    val15=stack(list(videos()))
    print('data',len(full[0]),len(val11[0]),len(val15[0]),flush=True)
    with open(HERE/'convergence.csv','w',newline='') as h:
        csv.writer(h).writerow(['trial','step','train_batch_mean','train_loss','train_error','val11_loss','val11_error','val15_loss','val15_error'])
    rotation_trial(full,'rotation',1250,True)
    depth_trial(1200)
    rotation_trial([a[:48] for a in full],'three',1250,False)
    rotation_trial(full,'nine',1250,False)
