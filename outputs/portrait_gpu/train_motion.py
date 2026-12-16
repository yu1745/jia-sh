"""Only RGB -> local 17-joint motion. No global trajectory, rotation or axis supervision."""
from clips import *
import sys,time,csv,torch
sys.path[:0]=[str(H.parent/'rgb'),str(H.parent/'motion/nonlinear')]
from train_rgb import RGB,camera,nn,F
from codec import load
def center(j):
    return (j[...,5:7,:].mean(-2,keepdim=True)+j[...,11:13,:].mean(-2,keepdim=True))*.5
def local(j):return j-center(j)
def targets(c):
    j=np.fromfile(W.parent/f"motion/{c['id']}.bin",'f').reshape(-1,17,3)[c['start']:c['start']+100]@camera(c).T+[-c['offset'],-c['height'],c['distance']]
    p=np.arctan2(c['aim']-c['height'],c['distance'])
    co,si=np.cos(p),np.sin(p)
    v=j@np.array([[1,0,0],[0,co,si],[0,-si,co]])
    u=.5+v[:,:,:2]*[16/9,-1]/(v[:,:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
    return j,(u*[108,192]+[2,0])/[112,192]
def dataset():
    x=torch.empty(len(jobs),25,192,112,12,dtype=torch.uint8,device='cuda')
    j,u=[torch.tensor(np.stack(t),device='cuda',dtype=torch.float32) for t in zip(*(targets(c) for c in jobs))]
    assert u.min()>0 and u.max()<1
    print('joint range',u.amin((0,1,2)),u.amax((0,1,2)),flush=True)
    for i,c in enumerate(jobs):
        a=torch.from_numpy(frames(c)[:,:,:,::-1].copy()).cuda().permute(0,3,1,2)
        a=F.pad(F.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
        x[i]=a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape_as(x[i]).round().byte()
    return x,local(j),u.reshape(-1,25,4,17,2).mean(2)
class Motion(nn.Module):
    def __init__(self,lift):
        super().__init__()
        base=RGB()
        self.stem=base.stem;self.heat=base.heat;self.visual=base.visual
        self.register_buffer('grid',torch.cartesian_prod((torch.arange(24)+.5)/24,(torch.arange(14)+.5)/14).flip(1))
        self.register_buffer('scale',torch.tensor([14.,24.]))
        self.register_buffer('plane',torch.tensor([1.28,-2.2]))
        self.lift=lift
        self.localfeat=nn.Linear(64,8)
        self.proj=nn.Sequential(nn.Linear(96+34+136,192),nn.LayerNorm(192),nn.SiLU())
        self.layers=nn.ModuleList(nn.Sequential(nn.Conv1d(192,192,3,padding=d,dilation=d,padding_mode='replicate'),nn.GroupNorm(8,192),nn.SiLU(),nn.Dropout(.1),nn.Conv1d(192,192,1)) for d in (1,2,4))
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,256),nn.SiLU(),nn.Linear(256,96))
    def forward(self,x,teacher):
        b=len(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.stem(x.flatten(0,1).permute(0,3,1,2))
            hm=self.heat(a).flatten(2).float()
            v=self.visual(a).reshape(b,25,96).float()
        mask=hm.softmax(-1)
        u=mask@self.grid
        feats=self.localfeat(mask@a.flatten(2).transpose(1,2).float())
        xy=local(u)*self.plane
        z=self.proj(torch.cat((xy.flatten(1)*3,feats.flatten(1),v.flatten(0,1)),1).reshape(b,25,-1)).transpose(1,2)
        for layer in self.layers:z=z+layer(z)
        tokens=self.head(z.transpose(1,2))
        if self.lift:
            prior=F.pad(xy,(0,1)).reshape(b,25,1,51).expand(-1,-1,4,-1).reshape(b,25,204)
            tokens=tokens+teacher.encode(prior)
        pred=local(teacher.decode(tokens).reshape(b,100,17,3))
        return pred,tokens,hm
@torch.no_grad()
def infer(m,x,teacher):
    m.eval();seq=[m(a.float()/127.5-1,teacher) for a in x.split(8)];m.train()
    return tuple(torch.cat(t) for t in zip(*seq))
def fit(data,teacher,seed,lift,steps=1600,warm=False):
    name=('warm' if warm else 'lift' if lift else 'plain')+str(seed)
    torch.manual_seed(seed)
    x,j,u=data
    target=teacher.encode(j.reshape(len(x),25,-1))
    m=Motion(lift).cuda()
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    if warm:
        pre=torch.optim.AdamW(list(m.stem.parameters())+list(m.heat.parameters()),lr=.001,fused=True,capturable=True)
        def pretrain():
            idx=torch.randint(48,len(x),(8,),device='cuda')
            a=x[idx].float()/127.5-1.
            a=a*(.8+.4*torch.rand(8,1,1,1,1,device='cuda'))+.2*torch.rand(8,1,1,1,1,device='cuda')-.1
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=m.heat(m.stem(a.flatten(0,1).permute(0,3,1,2))).flatten(2).float()
            gt=u[idx].reshape(-1,17,1,2)
            w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
            loss=-(w*logits.log_softmax(-1)).sum(-1).mean()
            pre.zero_grad(set_to_none=True);loss.backward();pre.step()
            return loss.detach()
        for _ in range(12):preloss=pretrain()
        pg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(pg,stream=torch.cuda.current_stream()):preloss=pretrain()
        for i in range(13,401):pg.replay()
        print('2d warmup',seed,preloss.item(),flush=True)
        torch.save(dict(stem=m.stem.state_dict(),heat=m.heat.state_dict()),H/f'warmup{seed}.pt')
        del pg
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True,capturable=True)
    def step():
        idx=torch.randint(48,len(x),(8,),device='cuda')
        a=x[idx].float()/127.5-1.
        a=a*(.8+.4*torch.rand(8,1,1,1,1,device='cuda'))+.2*torch.rand(8,1,1,1,1,device='cuda')-.1
        pred,z,hm=m(a,teacher)
        gt=u[idx].reshape(-1,17,1,2)
        w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
        heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
        delta=pred-j[idx]
        loss=8*delta.abs().mean()+10*delta.diff(dim=1).abs().mean()+2*(z-target[idx]).abs().mean()+.19*heat
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    torch.cuda.synchronize();start=time.perf_counter();best=float('inf');log=[]
    for i in range(13,steps+1):
        g.replay()
        if i%200==0 or i==50:
            p,z,_=infer(m,x[:16],teacher)
            e=(p-j[:16]).norm(dim=-1).mean().item()*1000
            row=[i,loss.item(),e,time.perf_counter()-start,torch.cuda.max_memory_allocated()/1e6]
            print(name,np.round(row,3),flush=True);log.append(row)
            if e<best:
                best=e;torch.save(dict(state=m.state_dict(),step=i,seed=seed,lift=lift),H/(name+'.pt'))
    ck=torch.load(H/(name+'.pt'),weights_only=True);m.load_state_dict(ck['state'])
    p,z,_=infer(m,x[16:48],teacher)
    print('TEST',name,ck['step'],(p-j[16:48]).norm(dim=-1).mean().item()*1000,flush=True)
    np.savez_compressed(H/(name+'.npz'),pred=p.cpu().numpy(),tokens=z.cpu().numpy(),gt=j[16:48].cpu().numpy())
    with open(H/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow('step loss val_joint_mm seconds peak_MB'.split());w.writerows(log)
if __name__=='__main__':
    torch.set_num_threads(3);cv2.setNumThreads(1)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        teacher=load('joint','cuda').requires_grad_(False)
        data=dataset()
        for seed in [551,907,177]:
            if 'warm' in sys.argv:
                fit(data,teacher,seed,False,1200,True);continue
            for lift in [False,True]:fit(data,teacher,seed,lift)

