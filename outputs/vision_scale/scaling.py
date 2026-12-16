from pathlib import Path
import sys,json,time,csv
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'vision_v1'))
import train as t
from train import torch,np,dev,mv,hip,forward,build
W=H.parents[1]/'work/scale'
jobs=json.loads((H/'manifest.json').read_text())
def read(c):
    path=W/(str(c['seed'])+'.npz')
    for _ in range(300):
        if path.exists():break
        time.sleep(1)
    a=np.load(path)
    f=a['frames'];z=a['z']
    fov=2*np.tan(np.deg2rad(c['fov']/2))
    x=mv.dt.ray(z[:,:,:2],a['xy'][:,34:37])*fov/mv.dt.FOV
    th=c['theta'];cos,sin=np.cos(th),np.sin(th)
    M=np.array([[cos,0,sin],[0,1,0],[-sin,0,cos]])
    joint=np.fromfile(W.parent/f"motion/{c['id']}.bin",'f').reshape(-1,17,3)
    y=joint[f[:,None]+np.arange(4)]@M.T+[0,-c['height'],c['distance']]
    assert np.abs(y[:,0,11:13,2].mean(1)-a['xy'][:,-1]).max()<.01
    _,r=mv.target(c['id'],f,th)
    return x,z[:,:,2],a['features'],y.reshape(100,17,3),r
def data(cfg):
    return [torch.tensor(np.stack(tup),device=dev,dtype=torch.float32) for tup in zip(*(read(c) for c in cfg))]
@torch.no_grad()
def evaluate(m,d,tag,seed,n,step):
    m.eval();x,s,v,j,r=d
    z,p=forward(m,x,s,v)
    q=hip(j)[:,::4]
    diff=(p-q)[:,:,2]
    base=q[:,:,2]-q[:,:1,2]
    err=(diff-diff[:,:1]).abs().mean(1)*1000
    centered=(diff-diff.mean(1,keepdim=True)).abs().mean(1)*1000
    if tag=='dev':return float(err.mean())
    with torch.random.fork_rng():
        row=t.score(m,d,True)
    for i,c in enumerate(testcfg):
        details.append([seed,n,step,c['id'],c['seed'],int(c['cut']!=None),float(err[i]),float(centered[i]),float(base[i].abs().mean()*1000)])
    cut=torch.tensor([c['cut']!=None for c in testcfg],device=dev)
    stats=[seed,n,step,row[0],row[3],*row[5:],float(err[~cut].mean()),float(err[cut].mean()),float(centered.mean()),float(base.abs().mean()*1000)]
    print(np.round(stats,2),flush=True);scores.append(stats)
    return stats
def run(ds,seed,n):
    torch.manual_seed(seed)
    m=build();m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.02,fused=True,capturable=True)
    label=t.token(ds[3]);q=hip(ds[3])[:,::4]
    def step():
        idx=torch.randint(len(q),(16,),device=dev)
        x,s=ds[0][idx],ds[1][idx]
        z,p=forward(m,x+torch.randn_like(x)*.00035,s+torch.randn_like(s)*.02,ds[2][idx])
        dz=z-label[idx];dp=p-q[idx]
        loss=dz.abs().mean()*6+dz.diff(dim=1).abs().mean()+dp.abs().mean()+.5*dp.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        return loss.detach()
    for _ in range(10):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    for i in range(11,3201):
        g.replay()
        if i%400==0:
            val=evaluate(m,valid,'dev',seed,n,i)
            history.append([seed,n,i,loss.item(),val]);m.train()
            if i in (1600,3200):
                evaluate(m,test,'test',seed,n,i)
                if seed==551:torch.save(m.state_dict(),H/f'net_{n}_{i}.pt')
def save():
    for name,cols,rows in [('metrics','seed frames step joint_mm rot_deg horizontal_mm vertical_mm depth_mm full_mm cut_mm centered_mm static_mm',scores),('clips','seed frames step vmd clip cut depth_mm centered_mm static_mm',details),('loss','seed frames step batch_loss dev_depth_mm',history)]:
        with open(H/(name+'.csv'),'w',newline='') as h:
            w=csv.writer(h);w.writerow(cols.split());w.writerows(rows)
if __name__=='__main__':
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),dev,flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        t.codec=t.load('joint',dev).requires_grad_(False)
        t.head=t.load_net('gap_transformer').requires_grad_(False)
        history=[];details=[];scores=[]
        testcfg=[c for c in jobs if c['id'] in [12,15]]
        valid=data([c for c in jobs if c['id']==11]);test=data(testcfg)
        old=build();old.load_state_dict(torch.load(H.parent/'vision_v1/augmented.pt',map_location=dev,weights_only=True))
        evaluate(old,test,'test',551,4500,0)
        for tier in [1,2,4]:
            ds=data([c for c in jobs if 0<=c['tier']<tier])
            for seed in [551,907,177]:
                run(ds,seed,tier*1800);save()
