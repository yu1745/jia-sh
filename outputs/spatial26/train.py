"""RGB -> 96 local motion coordinates + 12 center velocity values per four frames."""
import sys,json,time,csv,math
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
sys.path.insert(0,str(H.parent/'portrait_gpu'))
from train_motion import Motion,local,center,torch,nn,F,np,load,jobs,camera

class SpaceTime(nn.Module):
    def __init__(self):
        super().__init__()
        def attention():
            return nn.TransformerEncoderLayer(256,8,1024,.1,'gelu',batch_first=True,norm_first=True)
        self.space=attention()
        self.temporal=attention()
    def forward(self,x):
        b,t,k,d=x.shape
        x=self.space(x.reshape(b*t,k,d)).reshape(b,t,k,d)
        x=self.temporal(x.transpose(1,2).reshape(b*k,t,d))
        return x.reshape(b,k,t,d).transpose(1,2)

class TokenVideo(Motion):
    def __init__(self,dims=(512,6,8)):
        super().__init__(False)
        del self.layers,self.localfeat
        d,n,h=dims
        def conv(i,o,s=1):
            return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.GroupNorm(16,o),nn.SiLU())
        self.visual=nn.Sequential(conv(64,128,2),conv(128,256,2),conv(256,256),conv(256,256))
        self.joint=nn.Linear(64+2+2,256)
        self.path=nn.Linear(9,256)
        self.pos=nn.Parameter(torch.randn(1,1,42,256)*.02)
        self.time=nn.Parameter(torch.randn(1,25,1,256)*.02)
        self.st=nn.Sequential(*(SpaceTime() for _ in range(3)))
        self.proj=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,d))
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(d,h,d*4,.1,'gelu',batch_first=True,norm_first=True) for _ in range(n))
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,108))
        nn.init.normal_(self.head[-1].weight,std=.002)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x):
        b=len(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=self.stem(x.flatten(0,1).permute(0,3,1,2))
            hm=self.heat(a).flatten(2).float()
            v=self.visual(a).flatten(2).transpose(1,2).reshape(b,25,24,256)
        mask=hm.softmax(-1)
        u=(mask@self.grid).reshape(b,25,17,2)
        feats=(mask@a.flatten(2).transpose(1,2).float()).reshape(b,25,17,64)
        hip=u[:,:,11:13].mean(2)
        sh=u[:,:,5:7].mean(2)
        tr=torch.cat([hip,sh,(sh-hip).mul(self.plane).norm(dim=-1,keepdim=True),
                      u[:,:,15:17,1].mean(2,True),u[:,:,0,1:]],-1)
        key=torch.cat([(hip-.5)*3,(tr-tr[:,:1])*10],-1)
        parts=self.joint(torch.cat([feats,(u-.5)*3,(u-hip.unsqueeze(2))*self.plane*3],-1))
        # Keep spatial patches and joint identity through three rounds of attention.
        x=torch.cat([self.path(key).unsqueeze(2),parts,v.float()],2)+self.pos+self.time
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=self.st(x)
            z=self.proj(y[:,:,0]).float()
            for block in self.blocks:z=block(z)
        out=self.head(z.float())
        path=out[...,96:].reshape(b,100,3)*.25
        velocity=torch.diff(path,dim=1,prepend=path[:,:1])*30
        return out[...,:96],velocity.reshape(b,25,12),hm
def unpack(z,v,teacher):
    return local(teacher.decode(z).reshape(len(z),100,17,3)),v.reshape(len(z),100,3).cumsum(1)/30
def target(c):
    folder='scale10k' if 'delta' in c else 'motion'
    j=(np.memmap(W/f"{folder}/{c['id']}.bin",'f',mode='r').reshape(-1,17,3)[c['start']:c['start']+100]-np.asarray(c.get('delta',[0.,0.,0.])))@camera(c).T+[-c['offset'],-c['height'],c['distance']]
    p=np.arctan2(c['aim']-c['height'],c['distance'])
    co,si=np.cos(p),np.sin(p)
    v=j@np.array([[1,0,0],[0,co,si],[0,-si,co]])
    u=.5+v[:,:,:2]*[16/9,-1]/(v[:,:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
    return j,(u*[108,192]+[2,0])/[112,192]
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
import os,hashlib
from concurrent.futures import ThreadPoolExecutor
P=W/'scale10k'
CACHE=W/'fastscene/shards' if '--fast-cache' in sys.argv else P
SIZES={'spatial26':(512,6,8)}
TOTAL=30000
SEED=551
SHAPE=(25,192,112,12)
def atomic(file,data):
    temp=file.with_suffix('.tmp')
    if file.suffix=='.pt':torch.save(data,temp)
    else:temp.write_text(json.dumps(data,indent=2))
    os.replace(temp,file)
def labels(entries):
    j,u=[torch.tensor(np.stack(t),dtype=torch.float32) for t in zip(*(target(c) for c in entries))]
    assert u.min()>0 and u.max()<1 and torch.isfinite(j).all()
    c=center(j).squeeze(2)
    return local(j),c-c[:,:1],u.reshape(-1,25,4,17,2).mean(2)
def schedule():
    # 24 full epochs, 50 pairs of shards x 25 batches x 8 clips each.
    rng=np.random.default_rng(SEED)
    for epoch in range(TOTAL//1250):
        ids=np.arange(100)
        if epoch:rng.shuffle(ids)
        for pair in ids.reshape(-1,2):
            yield pair.copy(),rng.permutation(200).reshape(25,8)
class Reader:
    def __init__(self):
        self.labels={}
        self.buffers=[torch.empty((8,*SHAPE),dtype=torch.uint8,pin_memory=True) for _ in range(3)]
        self.done=[torch.cuda.Event() for _ in self.buffers]
        self.pool=ThreadPoolExecutor(1)
        self.parts={}
    def read(self,t,ids,ix):
        k=t%3
        self.done[k].synchronize()
        for old in list(self.parts):
            if old not in ids:del self.parts[old]
        for num in ids:
            if num in self.parts:continue
            base=CACHE/f's{num:03}'
            while not base.with_suffix('.json').exists():
                if (CACHE/'failed.txt').exists():raise RuntimeError('cache builder failed')
                time.sleep(1)
            if num not in self.labels:
                cs=json.loads(base.with_suffix('.json').read_text())['jobs']
                assert len(cs)==100 and all(c['id'] not in (11,12,15) for c in cs)
                self.labels[num]=labels(cs)
            self.parts[num]=np.load(base.with_suffix('.npy'),mmap_mode='r')
        out=self.buffers[k].numpy()
        refs=[]
        for i,j in enumerate(ix):
            num=ids[j//100]
            np.copyto(out[i],self.parts[num][j%100])
            refs.append([v[j%100] for v in self.labels[num]])
        return self.buffers[k],tuple(torch.stack(v) for v in zip(*refs))
    def batches(self,start,stop):
        futures={}
        for t,(pair,ix) in enumerate((pair,ix) for pair,perm in schedule() for ix in perm):
            if t<start:continue
            if t>=stop:break
            futures[t]=self.pool.submit(self.read,t,pair,ix)
            if len(futures)>=3:
                n=min(futures)
                yield n,futures.pop(n).result()
        for n,f in futures.items():yield n,f.result()
def validation(teacher):
    x=torch.from_numpy(np.load(W/'pretrain/v0.npy',mmap_mode='c')[:48]).cuda()
    alt=torch.from_numpy(np.load(W/'pretrain/v1.npy',mmap_mode='c')[16:48]).cuda()
    j,c,_=labels(jobs[:48])
    j=j.cuda();c=c.cuda()
    z=teacher.encode(j.reshape(48,25,204))
    return (x[:16],j[:16],c[:16],z[:16]),(torch.cat([x[16:],alt]),*[a[16:].repeat(2,*([1]*(a.ndim-1))) for a in (j,c,z)])
def fit(name,teacher,val,test,limit=TOTAL):
    dims=SIZES[name]
    resume=P/(name+'_last.pt')
    sig=hashlib.sha256((P/'plan.json').read_bytes()+str(CACHE.name).encode()).hexdigest()
    state=torch.load(resume,map_location='cpu',weights_only=True) if resume.exists() else None
    if state:
        assert state['plan']==sig and state['dims']==dims and state['seed']==SEED
    begin=state['step'] if state else 0
    if begin>=TOTAL and (H/(name+'.npz')).exists():return
    torch.manual_seed(SEED)
    m=TokenVideo(dims).cuda()
    ck=torch.load(H.parent/f'torso/warmup{SEED}.pt',map_location='cpu',weights_only=True)
    m.stem.load_state_dict(ck['stem']);m.heat.load_state_dict(ck['heat'])
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    params=sum(p.numel() for p in m.parameters())
    print(name,params,'resume',begin,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=torch.tensor(.00003,device='cuda'),fused=True,capturable=True)
    lr=opt.param_groups[0]['lr']
    reader=Reader()
    buf=torch.empty((8,*SHAPE),device='cuda',dtype=torch.uint8)
    j,c,u=[torch.empty((8,*shape),device='cuda') for shape in [(100,17,3),(100,3),(25,17,2)]]
    aug=torch.rand(TOTAL,2,8,1,1,1,1,device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED+7))
    rates=torch.tensor([.00035*min((i+1)/500,1)*(.15+.85*.5*(1+math.cos(math.pi*max(0,i-500)/(TOTAL-500)))) for i in range(TOTAL)],device='cuda')
    jitter=torch.empty_like(aug[0])
    def stage(i,batch):
        x,target=batch
        buf.copy_(x,non_blocking=True);reader.done[i%3].record()
        for out,a in zip((j,c,u),target):out.copy_(a,non_blocking=True)
        lr.copy_(rates[i]);jitter.copy_(aug[i])
    def step():
        inp=(buf.float()/127.5-1)*(.8+.4*jitter[0])+.2*jitter[1]-.1
        a,b,hm=m(inp)
        gt=u.reshape(-1,17,1,2)
        w=(-((gt-m.grid)*m.scale).square().sum(-1)/.85).softmax(-1)
        heat=-(w*hm.log_softmax(-1)).sum(-1).mean()
        pose,tr=unpack(a,b,teacher)
        dj=pose-j;dc=tr-c
        z=teacher.encode(j.reshape(8,25,204))
        loss=8*dj.abs().mean()+10*dj.diff(dim=1).abs().mean()+2*(a-z).abs().mean()+.19*heat+3*dc.abs().mean()+5*dc.diff(dim=1).abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    # Initialize the graph before restoring, then copy optimizer moments in place.
    for i,batch in reader.batches(0,12):stage(i,batch);loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    log=[];best=float('inf')
    if state:
        m.load_state_dict(state['model'])
        for key,values in opt.state_dict()['state'].items():
            for field,tensor in values.items():tensor.copy_(state['opt']['state'][key][field])
        assert int(next(iter(opt.state.values()))['step'].item())==begin
        torch.cuda.set_rng_state(state['rng'])
        log=state['log'];best=state['best']
        del state
    tick=time.perf_counter()
    for i,batch in reader.batches(max(12,begin),limit):
        stage(i,batch);g.replay()
        t=i+1
        if t%100==0 or t in (25,50):
            value=loss.item()
            if not math.isfinite(value):raise RuntimeError('nonfinite loss')
            print(name,t,round(value,5),round(time.perf_counter()-tick,1),flush=True)
            atomic(H/'status.json',dict(model=name,steps=t,total=TOTAL,loss=value,previous_checkpoint=log[-1][0] if log else 0))
        if t%1000==0 or t in (25,50,250,500,1600):
            metrics=evaluate(m,*val,teacher)
            if t==1600:
                atomic(H/'spatial26_1600.pt',dict(state=m.state_dict(),params=params,seed=SEED,step=t,dims=dims))
                scores=evaluate(m,*test,teacher,'spatial26_1600')
                atomic(H/'test_1600.json',dict(step=t,**dict(zip(cols.split(),scores))))
            score=metrics[1]+metrics[5]
            assert math.isfinite(score)
            log.append([t,value,lr.item(),*metrics,score])
            if score<best:
                best=score;atomic(H/(name+'.pt'),dict(state=m.state_dict(),params=params,seed=SEED,step=t,dims=dims))
            assert int(next(iter(opt.state.values()))['step'].item())==t
            atomic(resume,dict(model=m.state_dict(),opt=opt.state_dict(),dims=dims,step=t,seed=SEED,plan=sig,rng=torch.cuda.get_rng_state(),best=best,log=log))
            with (H/(name+'.csv.tmp')).open('w',newline='') as f:
                w=csv.writer(f);w.writerow(('step loss lr '+cols+' score').split());w.writerows(log)
            os.replace(H/(name+'.csv.tmp'),H/(name+'.csv'))
            print('validated',name,t,metrics[1],metrics[4],flush=True)
    reader.pool.shutdown()
    if limit==TOTAL:
        ck=torch.load(H/(name+'.pt'),map_location='cpu',weights_only=True);m.load_state_dict(ck['state'])
        scores=evaluate(m,*test,teacher,name)
        atomic(H/(name+'_test.json'),dict(step=ck['step'],**dict(zip(cols.split(),scores))))
        print('test',name,scores,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        teacher=load('joint','cuda').requires_grad_(False)
        val,test=validation(teacher)
        if 'prime' in sys.argv:fit('spatial26',teacher,val,test,25)
        else:
            for name in SIZES:
                fit(name,teacher,val,test)
                torch.cuda.empty_cache()
            atomic(H/'status.json',dict(finished=True,models=list(SIZES),steps=TOTAL))

