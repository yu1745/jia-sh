"""Matched pretraining for foreground masking and paired limb descriptors."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work/body_pretrain'
sys.path.insert(0,str(H.parent/'visual_pretrain'))
from pretrain import torch,nn,F,np,time,csv,images,SSL,objective,B,T
from train_motion import targets,jobs
MODES=['heat','global','parts','combined','foreground']
class Body(SSL):
    def __init__(self):
        super().__init__()
        self.heat=nn.Conv2d(64,17,1)
        self.part=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64))
        self.register_buffer('grid',torch.cartesian_prod((torch.arange(24)+.5)/24,(torch.arange(14)+.5)/14).flip(1))
        self.register_buffer('scale',torch.tensor([14.,24.]))
        self.register_buffer('ends',torch.tensor([9,10,15,16,7,8,13,14]))
    def recon(self,im,mask,alpha):
        hide=mask.repeat_interleave(2,1).repeat_interleave(16,2).repeat_interleave(16,3)
        b=len(im)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=self.stem(im.masked_fill(hide,0.).flatten(0,1).permute(0,3,1,2))
            pred=self.decoder(f.reshape(b,T,64,24,14).transpose(1,2).contiguous(memory_format=torch.channels_last_3d)).float()
        y=F.avg_pool2d(im.flatten(0,1).permute(0,3,1,2),8).reshape(b,T,12,24,14).transpose(1,2)
        err=pred-y
        w=hide[:,:,::8,::8].permute(0,4,1,2,3).float()*(1+11*alpha[:,None])
        return (w*err.abs()).mean()/w.mean()+.5*(w[:,:,1:]*err.diff(dim=2).abs()).mean()/w[:,:,1:].mean()
    def supervise(self,im,uv,mode):
        b=len(im)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=self.stem(im.flatten(0,1).permute(0,3,1,2))
            logits=self.heat(f).flatten(2).float()
        dist=((uv.reshape(-1,17,1,2)-self.grid)*self.scale).square().sum(-1)
        heat=-((-dist/.85).softmax(-1)*logits.log_softmax(-1)).sum(-1).mean()
        loss=heat
        if mode in ('global','combined'):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                v=self.visual[:2](f)
                v=F.adaptive_avg_pool2d(v,(2,2)).reshape(b,2,T//2,-1).mean(2)
                z=F.normalize(self.embed(v.flatten(1)).float(),dim=1)
            loss=loss+.2*objective(z)
        if mode in ('parts','combined'):
            # Same shared projector, no side IDs or coordinates fed to it. Two
            # 16-frame intervals per limb, pool endpoint and adjacent joint separately.
            w=(-dist.index_select(1,self.ends)/1.5).softmax(-1)
            roi=(w@f.flatten(2).transpose(1,2).float()).reshape(b,2,2,2,2,4,64).mean(3)
            z=roi.permute(0,1,4,2,3,5).reshape(-1,256)
            loss=loss+.15*objective(F.normalize(self.part(z),dim=1))
        return loss
def trial(x,uv,alpha,mode,seed):
    torch.manual_seed(seed)
    m=Body().cuda()
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    m.decoder.to(memory_format=torch.channels_last_3d)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,fused=True,capturable=True)
    def step():
        idx=torch.rand(288,device='cuda').topk(B).indices+48
        t=torch.randint(9,(B,1),device='cuda')+torch.arange(T,device='cuda')
        im=x[:,idx[:,None],t].flatten(0,1).float()/127.5-1
        im=im*(.8+.4*torch.rand(2*B,1,1,1,1,device='cuda'))+.2*torch.rand(2*B,1,1,1,1,device='cuda')-.1
        mask=torch.rand(2*B,T//2,12,7,1,device='cuda')<.5
        ti=t+((7*idx[:,None])%10)
        if mode=='foreground':
            loss=m.recon(im,mask,alpha[:,idx[:,None],ti].flatten(0,1))
        else:
            loss=m.supervise(im,uv[idx[:,None],ti].repeat(2,1,1,1),mode)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.)
        opt.step()
        return loss.detach()
    for _ in range(12):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    start=time.perf_counter();log=[]
    for i in range(13,401):
        g.replay()
        if i%100==0 or i==25:
            log.append([mode,seed,i,loss.item(),time.perf_counter()-start])
    print(log[-1],flush=True)
    torch.save(m.state_dict(),H/f'{mode}{seed}_ssl.pt')
    return log
if __name__=='__main__':
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        x=images()
        uv=torch.tensor(np.stack([targets(c)[1] for c in jobs]),device='cuda',dtype=torch.float32).reshape(-1,25,4,17,2).mean(2)
        alpha=torch.from_numpy(np.load(W/'alpha.npy')).cuda()
        with open(H/'pretraining.csv','w',newline='') as h:
            w=csv.writer(h);w.writerow('method seed step loss seconds'.split())
            for seed in [551,907,177]:
                for mode in MODES:
                    w.writerows(trial(x,uv,alpha,mode,seed));h.flush()
