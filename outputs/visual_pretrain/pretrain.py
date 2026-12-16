"""Two-view self-supervision on training clips. No joint annotations are used here."""
from pathlib import Path
import sys,time,csv
H=Path(__file__).resolve().parent
P=H.parents[1]/'work/pretrain'
sys.path.insert(0,str(H.parent/'portrait_gpu'))
from train_motion import Motion,torch,nn,F,np
B,T=12,8
def images():
    # 16 contiguous four-frame units per source, with reproducible varied offset.
    result=torch.empty(2,336,16,192,112,12,device='cuda',dtype=torch.uint8)
    for k in range(2):
        data=np.load(P/f'v{k}.npy',mmap_mode='r')
        for i in range(0,336,8):
            a=np.stack([data[j,(7*j)%10:(7*j)%10+16] for j in range(i,i+8)])
            result[k,i:i+8].copy_(torch.from_numpy(a))
    return result
class SSL(nn.Module):
    def __init__(self):
        super().__init__()
        m=Motion(False)
        self.stem=m.stem;self.visual=m.visual
        self.decoder=nn.Sequential(nn.Conv3d(64,48,(3,3,3),padding=1),nn.GroupNorm(6,48),nn.SiLU(),nn.Conv3d(48,12,1))
        self.embed=nn.Sequential(nn.Linear(96*4*2,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,96))
    def forward(self,x,hide):
        b=len(x)
        masks=hide.repeat_interleave(2,1).repeat_interleave(16,2).repeat_interleave(16,3)
        a=x.masked_fill(masks,0.).flatten(0,1).permute(0,3,1,2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=self.stem(a)
            v=self.visual[:2](f)
            v=F.adaptive_avg_pool2d(v,(2,2)).reshape(b,2,T//2,-1).mean(2)
            z=F.normalize(self.embed(v.flatten(1)).float(),dim=1)
            pred=self.decoder(f.reshape(b,T,64,24,14).transpose(1,2).contiguous(memory_format=torch.channels_last_3d)).float()
        y=F.avg_pool2d(x.flatten(0,1).permute(0,3,1,2),8).reshape(b,T,12,24,14).transpose(1,2)
        mask=masks[:,:,::8,::8].permute(0,4,1,2,3).float()
        err=pred-y
        rec=(err.abs()*mask).mean()/mask.mean().clamp(min=.01)
        vel=(err.diff(dim=2).abs()*mask[:,:,1:]).mean()/mask[:,:,1:].mean().clamp(min=.01)
        return z,rec,vel
def objective(z):
    a,b=z.chunk(2)
    s=a@b.T/.10
    k=torch.arange(len(a),device='cuda')
    return (F.cross_entropy(s,k)+F.cross_entropy(s.T,k))*.5
def method(x,mode,seed,steps=400):
    torch.manual_seed(seed)
    m=SSL().cuda()
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    m.decoder.to(memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True,capturable=True)
    def step():
        idx=torch.rand(288,device='cuda').topk(B).indices+48
        t=torch.randint(9,(B,1),device='cuda')+torch.arange(T,device='cuda')
        im=x[:,idx[:,None],t].flatten(0,1).float()/127.5-1
        im=im*(.8+.4*torch.rand(2*B,1,1,1,1,device='cuda'))+.2*torch.rand(2*B,1,1,1,1,device='cuda')-.1
        mask=torch.rand(2*B,T//2,12,7,1,device='cuda')<(.5 if mode!='contrast' else 0.)
        z,rec,vel=m(im,mask)
        ce=objective(z)
        loss=(rec+.5*vel if mode!='contrast' else 0)+(.2*ce if mode!='masked' else 0)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    start=time.perf_counter();log=[]
    for i in range(13,steps+1):
        g.replay()
        if i%100==0 or i==10 or i==25:
            with torch.no_grad(),torch.random.fork_rng():
                torch.manual_seed(10)
                m.eval()
                im=x[:,:16,4:12].flatten(0,1).float()/127.5-1
                mask=torch.rand(32,4,12,7,1,device='cuda')<.5
                _,rec,vel=m(im,mask)
                z,_,_=m(im,mask&False)
                u,v=z.chunk(2);s=u@v.T
                acc=(s.argmax(1)==torch.arange(16,device='cuda')).float().mean()
                log.append([mode,seed,i,loss.item(),rec.item(),vel.item(),acc.item(),time.perf_counter()-start])
                print(log[-1],flush=True);m.train()
    torch.save(m.state_dict(),H/f'{mode}{seed}_ssl.pt')
    return log
if __name__=='__main__':
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        x=images()
        with open(H/'pretraining.csv','w',newline='') as h:
            w=csv.writer(h);w.writerow('method seed step loss dev_mask_mae dev_change_mae dev_pair_top1 seconds'.split())
            for seed in [551,907,177]:
                for mode in ['masked','contrast','joint']:
                    w.writerows(method(x,mode,seed));h.flush()
