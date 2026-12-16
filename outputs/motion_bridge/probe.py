"""Supervised action readout. Probe only frozen tokens, never train on the axes or Bilibili labels."""
from train_rgb import *
sys.path.insert(0,str(HERE.parent/'semantic_proto'))
import evaluate as ev
from inference import actions,axes,decode
from scipy.ndimage import gaussian_filter1d
import audit
class Probe(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.inp=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,160),nn.GELU())
        self.layers=nn.ModuleList([nn.Sequential(nn.GroupNorm(8,160),nn.Conv1d(160,160,5,padding=2*i,dilation=i),
                                                nn.GELU(),nn.Dropout(.07),nn.Conv1d(160,160,1)) for i in [1,2,4,1]])
        self.head=nn.Sequential(nn.LayerNorm(160),nn.Linear(160,128),nn.GELU(),nn.Linear(128,60))
    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self.inp(x.float()).transpose(1,2)
            for block in self.layers:h=h+block(h)
            return self.head(h.transpose(1,2)).float().reshape(-1,240,15)
def loadprobe(tag,width):
    model=Probe(width).cuda()
    model.load_state_dict(torch.load(HERE/f'{tag}.pt',weights_only=True))
    return model.requires_grad_(False).eval()
@torch.no_grad()
def feature(name,x):
    if name=='grid':return x
    if name=='h':return x[:,:,:160]
    if name.startswith('teacher'):
        model=frozen(name+'.pt')
        z=torch.cat([model.tokens(directions(j)) for j in semantic_motion().split(96)])
        return torch.cat([z,z[-65:],z[-65:]],0)
    net=load_rgb(name)
    return torch.cat([net(i) for i in x.split(96)])
def objective(q,y,weight):
    error=q-y
    mag=y[...,:13].abs()
    weight_rule=1+mag*3+weight*mag.square()
    return (error[...,:13].square()*weight_rule).mean()+.28*error[...,13:].square().mean()+.12*change(error).abs().mean()
def run(name,x,y,strong):
    t=time.time()
    tag='probe_'+name+('_balanced' if strong else '')
    v=feature(name,x)
    torch.manual_seed(772)
    model=Probe(v.size(2)).cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=list(model.parameters());dest=list(ema.parameters())
    lr=torch.tensor(.0001,device=D)
    opt=torch.optim.AdamW(src,lr=lr,weight_decay=.03,betas=(.9,.97),fused=True,capturable=True)
    total=torch.zeros((),device=D)
    wt=torch.tensor([0.]*11+[40.,9.],device=D) if strong else torch.zeros(13,device=D)
    def step():
        opt.zero_grad(set_to_none=True)
        i=torch.randint(1764,(32,),device=D)
        loss=objective(model(v[i]),y[i],wt)
        loss.backward()
        nn.utils.clip_grad_norm_(src,1.)
        opt.step()
        total.add_(loss.detach())
    log=[];best=1e6
    steps=2400
    for i in range(steps):
        lr.fill_(.0006*min((i+1)/100,1)*(.05+.95*math.cos(math.pi*i/steps/2)**2))
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%200==0:
            with torch.no_grad():
                dev=objective(ema(v[1764:1806]),y[1764:1806],wt).item()
            loss=total.item()/200;total.zero_()
            assert np.isfinite([loss,dev]).all()
            if dev<best:
                torch.save(ema.state_dict(),HERE/(tag+'.pt'));best=dev
            log.append(dict(step=i+1,loss=loss,dev=dev,seconds=round(time.time()-t,2)))
    (HERE/(tag+'.json')).write_text(json.dumps(log,indent=2))
    test=loadprobe(tag,v.size(2))
    with torch.no_grad():
        raw=torch.cat([test(b) for b in v[1806:].split(48)])
        np.save(P/(tag+'.npy'),raw.cpu().numpy())
    labels=np.load(W/'semantic_proto/labels.npz')['labels'][1806:]
    m=ev.measures(actions(raw).cpu().numpy(),labels)
    print(tag,np.round(m['mae'],3),[round(m['rules'][k]['f1'] or 0,3) for k in ('arm_side','arm_up','turn','squat')],round(time.time()-t,1),flush=True)
    (HERE/(tag+'_test.json')).write_text(json.dumps(m,indent=2,allow_nan=False))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--strong',action='store_true')
    a=p.parse_args()
    x=torch.tensor(np.load(P/'rgb.npy'),device=D)
    y=torch.tensor(np.load(W/'semantic_proto/labels.npz')['labels'][:,:,:15],device=D)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in a.names:run(name,x,y,a.strong)
if __name__=='__main__':main()
