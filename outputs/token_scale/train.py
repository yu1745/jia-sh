"""RGB -> 96 local motion coordinates + 12 center velocity values per four frames."""
import sys,json,time,csv,math
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
sys.path.insert(0,str(H.parent/'portrait_gpu'))
from train_motion import Motion,local,center,torch,nn,F,np,load,jobs,camera
class TokenVideo(Motion):
    def __init__(self,large):
        super().__init__(False)
        del self.layers
        d,n,h=(512,8,8) if large else (192,4,6)
        self.proj=nn.Sequential(nn.Linear(266,d),nn.LayerNorm(d),nn.SiLU())
        self.path=nn.Linear(9,d)
        self.time=nn.Parameter(torch.randn(1,25,d)*.02)
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(d,h,d*4,.1,'gelu',batch_first=True,norm_first=True) for _ in range(n))
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,108))
        nn.init.normal_(self.head[-1].weight,std=.002)
        nn.init.zeros_(self.head[-1].bias)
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
        key=torch.cat([(hip-.5)*3,(tr-tr[:,:1])*10],-1)
        z=self.proj(torch.cat((((u-hip.unsqueeze(2))*self.plane*3).flatten(2),feats.reshape(b,25,-1),v),-1))+self.path(key)+self.time
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for block in self.blocks:z=block(z)
        out=self.head(z.float())
        # Fixed metric scale, never normalized by sequence amplitude.
        path=out[...,96:].reshape(b,100,3)*.25
        velocity=torch.diff(path,dim=1,prepend=path[:,:1])*30
        return out[...,:96],velocity.reshape(b,25,12),hm
def unpack(z,v,teacher):
    return local(teacher.decode(z).reshape(len(z),100,17,3)),v.reshape(len(z),100,3).cumsum(1)/30
def target(c):
    folder='motion' if c['id']<1000 else 'token_scale'
    j=np.fromfile(W/f"{folder}/{c['id']}.bin",'f').reshape(-1,17,3)[c['start']:c['start']+100]@camera(c).T+[-c['offset'],-c['height'],c['distance']]
    p=np.arctan2(c['aim']-c['height'],c['distance'])
    co,si=np.cos(p),np.sin(p)
    v=j@np.array([[1,0,0],[0,co,si],[0,-si,co]])
    u=.5+v[:,:,:2]*[16/9,-1]/(v[:,:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
    return j,(u*[108,192]+[2,0])/[112,192]
def dataset(teacher):
    new=json.loads((H/'jobs.json').read_text())
    alljobs=jobs+new
    j,u=[torch.tensor(np.stack(t),device='cuda',dtype=torch.float32) for t in zip(*(target(c) for c in alljobs))]
    assert u.min()>0 and u.max()<1
    c=center(j).squeeze(2)
    c=c-c[:,:1]
    j=local(j)
    z=teacher.encode(j.flatten(2).reshape(len(j),25,204))
    u=u.reshape(-1,25,4,17,2).mean(2)
    def read(f):return torch.from_numpy(np.load(f,mmap_mode='c'))
    x=torch.cat([read(W/'pretrain/v0.npy'),read(W/'token_scale/rgb.npy')[:len(new)]])
    test=torch.cat([x[16:48],read(W/'pretrain/v1.npy')[16:48]]).cuda()
    return x,j,c,z,u,test
@torch.no_grad()
def evaluate(m,x,j,c,z,teacher,save=None):
    m.eval()
    a,b,_=zip(*(m(batch.float()/127.5-1) for batch in x.split(8)))
    a,b=torch.cat(a),torch.cat(b)
    m.train()
    pose,tr=unpack(a,b,teacher)
    d=(tr-c).abs()*1000
    e=(pose-j).norm(dim=-1).mean((1,2))*1000
    vel=(torch.diff(tr-c,dim=1)*30).abs().mean((1,2))
    t=torch.column_stack(((a-z).abs().mean((1,2)),e,d.mean(1),d.mean((1,2)),vel,tr[:,:,2].abs().mean(1)*1000,c[:,:,2].abs().mean(1)*1000))
    if save:
        np.savez_compressed(H/(save+'.npz'),pose=a.cpu().numpy(),velocity=b.cpu().numpy(),metrics=t.cpu().numpy(),path=tr.cpu().numpy(),truth=c.cpu().numpy())
    return t.mean(0).tolist()
cols='token_mae joint_mm horizontal_mm vertical_mm depth_mm xyz_mm velocity_mae depth_abs_mm true_depth_abs_mm'
def fit(name,data,teacher,steps=1600,seed=551):
    x,j,c,z,u,test=data
    torch.manual_seed(seed)
    m=TokenVideo(name.startswith('large')).cuda()
    ck=torch.load(H.parent/f'torso/warmup{seed}.pt',map_location='cpu',weights_only=True)
    m.stem.load_state_dict(ck['stem']);m.heat.load_state_dict(ck['heat'])
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    params=sum(p.numel() for p in m.parameters())
    n=len(jobs) if name.startswith('base') else len(x)
    print(name,params,n-48,flush=True)
    val=x[:16].cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.00003,device='cuda'),fused=True,capturable=True)
    indices=torch.randint(48,n,(steps,8),generator=torch.Generator().manual_seed(seed))
    idx=torch.zeros(8,dtype=torch.long,device='cuda')
    buf=torch.empty_like(x[:8],device='cuda')
    # Two pinned staging buffers. Stream events protect asynchronous copies.
    cpu=[torch.empty_like(x[:8],pin_memory=True) for _ in range(2)]
    events=[torch.cuda.Event() for _ in range(2)]
    aug=torch.rand(steps,2,8,1,1,1,1,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed+7))
    ii=indices.cuda()
    rates=torch.tensor([.00035*min((i+1)/100,1)*(.15+.85*.5*(1+math.cos(math.pi*max(0,i-100)/(steps-100)))) for i in range(steps)],device='cuda')
    def stage(i):
        k=i%2
        if i>=2:events[k].synchronize()
        torch.index_select(x,0,indices[i],out=cpu[k])
        buf.copy_(cpu[k],non_blocking=True);events[k].record()
        idx.copy_(ii[i]);opt.param_groups[0]['lr'].copy_(rates[i])
        jitter.copy_(aug[i])
    jitter=torch.empty_like(aug[0])
    def step():
        inp=(buf.float()/127.5-1)*(.8+.4*jitter[0])+.2*jitter[1]-.1
        a,b,hm=m(inp)
        gt=u[idx].reshape(-1,17,1,2)
        w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
        heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
        pose,tr=unpack(a,b,teacher)
        dj=pose-j[idx];dc=tr-c[idx]
        loss=8*dj.abs().mean()+10*dj.diff(dim=1).abs().mean()+2*(a-z[idx]).abs().mean()+.19*heat+3*dc.abs().mean()+5*dc.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for i in range(12):stage(i);loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    best=float('inf');log=[];start=time.perf_counter()
    for i in range(12,steps):
        stage(i);g.replay()
        if (i+1)%200==0 or i==49:
            metrics=evaluate(m,val,j[:16],c[:16],z[:16],teacher)
            score=metrics[1]+metrics[5]
            print(name,i+1,round(loss.item(),3),np.round(metrics[1:6],1),round(time.perf_counter()-start,1),flush=True)
            log.append([i+1,loss.item(),*metrics,score])
            if score<best:
                best=score;torch.save(dict(state=m.state_dict(),params=params,seed=seed,step=i+1),H/(name+'.pt'))
    ck=torch.load(H/(name+'.pt'),weights_only=True)
    m.load_state_dict(ck['state'])
    metrics=evaluate(m,test,*[t[16:48].repeat(2,*([1]*(t.ndim-1))) for t in (j,c,z)],teacher,name)
    print('TEST',name,ck['step'],np.round(metrics,4),flush=True)
    with (H/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(('step loss '+cols+' score').split());writer.writerows(log)
if __name__=='__main__':
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        teacher=load('joint','cuda').requires_grad_(False)
        data=dataset(teacher)
        for name in sys.argv[1:] or ['base','wide_data','large']:
            fit(name,data,teacher)
