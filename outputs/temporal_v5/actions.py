"""Only action targets in the pure arm. The no6 control keeps heading and masked restoration."""
from experiment import features,home,load_model,MEAN,STD,REAL,PAIRED
from sampling import *
from fit import Net,order
from torch import nn
import copy,gc
from torch.nn import functional as F
OUT=ROOT/'motion'
OUT.mkdir(exist_ok=True)
class Motion(Net):
    def __init__(self):
        super().__init__('vj')
        # Match the original initialization of the first 32 channels in each frame.
        old=self.actions[-1]
        new=nn.Linear(160,128)
        with torch.no_grad():
            new.weight.copy_(old.weight.view(4,38,160)[:,:32].reshape(128,160))
            new.bias.copy_(old.bias.view(4,38)[:,:32].reshape(128))
        self.actions[-1]=new
        del self.six,self.restore,self.projection,self.mix
        self.register_buffer('center',torch.tensor(MEAN))
        self.register_buffer('scale',torch.tensor(STD))

    def forward(self,x,hide=None,*,standardized=False):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=(x.float()-self.mean)*self.inv
            if hide is not None:raw=raw.masked_fill(hide[:,:,None,None],0)
            h=self.spatial(raw)
            if hide is not None:h=torch.where(hide.unsqueeze(-1),self.mask,h)
            z=self.token(self.transformer(self.local(h.transpose(1,2)).transpose(1,2)+self.pos))
            q=self.actions(z).reshape(-1,240,32).float()
        return q if standardized else (q*self.scale+self.center).clamp(-1,1)

def location(k,mode):return OUT/f'{k}_{mode}'
def write(model,file):
    tmp=file.with_suffix('.tmp')
    torch.save(model.state_dict(),tmp);tmp.replace(file)

def build(k,mode,second):
    torch.manual_seed(1303)
    if mode=='pure':
        model=Motion()
        if second:model.load_state_dict(torch.load(location(k,mode)/'pre.pt',weights_only=True,map_location='cpu'))
    elif mode=='no6':
        assert second
        model=Net('vj')
        model.load_state_dict(torch.load(home(k)/'pre.pt',weights_only=True,map_location='cpu'))
        del model.six
    else:raise ValueError(mode)
    assert not hasattr(model,'six')
    return model

def train_phase(k,mode,second,x,*,factory=None,folder=None,logs=CACHE,continuous=None):
    if folder is None:folder=location(k,mode)
    folder.mkdir(exist_ok=True,parents=True)
    label='final' if second else 'pre'
    if (folder/(label+'.pt')).exists():return
    if continuous is None:
        idx=np.r_[0:D,L:n]
        data=np.load(P/'targets.npz')
        y=data['truth'][idx,:,:32]
        goal=torch.from_numpy((y-MEAN)/STD).cuda()
        w=torch.from_numpy(data['quality'][idx]).cuda()
        if mode=='no6':heading=torch.from_numpy(data['physical'][idx,:,5:]).cuda()
    else:
        assert mode=='pure'
        goal=continuous.targets.cuda().repeat_interleave(4,dim=1)
        w=goal.new_ones((len(goal),1,1))
    model=build(k,mode,second) if factory is None else factory(second)
    if not second:
        z=x[:N:5,::6,::4].float()
        std,mu=torch.std_mean(z,dim=(0,1,2))
        model.mean.copy_(mu);model.inv.copy_(std.clamp_min(.005).reciprocal())
    model=model.cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    src=list(p.detach() for p in model.parameters())
    dest=list(ema.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=torch.tensor(.00001,device='cuda'),weight_decay=.025,fused=True,capturable=True)
    b=16
    index=torch.empty(b,device='cuda',dtype=torch.long)
    slots=[torch.empty_like(x[:b],pin_memory=True) for i in range(3)]
    ev=[torch.cuda.Event() for i in slots]
    buf=torch.empty_like(x[:b],device='cuda')
    stat=torch.zeros(2,device='cuda')
    torch.manual_seed(1733 if second else 1303)
    def step():
        opt.zero_grad(set_to_none=True)
        mask=(torch.rand((b,30),device='cuda')<.12).repeat_interleave(2,dim=1)
        if mode=='pure':
            q=model(buf,mask,standardized=True)
            other=0.
        else:
            p,_,_,ssl=model(buf,mask,False)
            q=p[:,:,:32]
            hd=(p[:,:,36:]-heading[index]).square().mean()
            other=.4*hd+.055*ssl
        aux=((q-goal[index]).square()*w[index]).mean()
        loss=(.3*aux+other)*(.3 if second else 1.)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        stat.add_(torch.stack([loss,aux]).detach())
    history=[];steps=1500 if second else 2125
    start=time.time()
    sampling=order if continuous is None else continuous.order
    for i,ix in enumerate(sampling(second,steps)):
        slot=i%3;xs=torch.from_numpy(ix);index.copy_(xs)
        ev[slot].synchronize()
        if continuous is None:torch.index_select(x,0,xs,out=slots[slot])
        else:continuous.gather(ix,slots[slot])
        buf.copy_(slots[slot],non_blocking=True);ev[slot].record()
        lr=(.00018 if second else .00053)*min((i+1)/100,1)*(.06+.94*np.cos(np.pi*i/(1500 if second else 2500)/2)**2)
        opt.param_groups[0]['lr'].fill_(float(lr))
        if i<12:step()
        else:
            if i==12:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            graph.replay()
        if (i+1)%5==0:torch._foreach_lerp_(dest,src,max(.09,5/(i+1)))
        if (i+1)%125==0:
            with torch.no_grad():
                q=torch.cat([ema(b.cuda(),standardized=True) if mode=='pure' else ema(b.cuda(),second=False)[0][:,:,:32] for b in x[N:D].split(16)])
                error=float((q-goal[N:D]).abs().mean())
            row=dict(step=i+1,loss=(stat/125).tolist(),dev=error,seconds=time.time()-start)
            assert np.isfinite(row['loss']+[error]).all()
            history.append(row);stat.zero_()
            print(k,mode,label,i+1,round(row['loss'][1],4),round(error,4),round(row['seconds'],1),flush=True)
            (logs/f'{k}_{mode}_{label}.json').write_text(json.dumps(history))
    write(ema,folder/(label+'.pt'))
    torch.cuda.synchronize()

def fit_actions(k,pre_only=False):
    x=features(k,np.arange(D) if pre_only else np.r_[0:D,L:n])
    phases=[('pure',False)] if pre_only else [('no6',True),('pure',False),('pure',True)]
    for mode,second in phases:
        train_phase(k,mode,second,x)
        gc.collect();torch.cuda.empty_cache()

@torch.inference_mode()
def predict_actions(k,mode,x):
    if mode=='joint':model=load_model(k,'joint')
    else:
        model=build(k,mode,mode=='no6')
        model.load_state_dict(torch.load(location(k,mode)/'final.pt',map_location='cpu',weights_only=True))
        model=model.cuda().eval()
    if mode=='pure':return torch.cat([model(a.cuda()) for a in x.split(16)]).cpu().numpy()
    p=torch.cat([model(a.cuda(),second=False)[0][:,:,:32] for a in x.split(16)]).cpu().numpy()
    return (p*STD+MEAN).clip(-1,1)

def evaluate_actions(k):
    from metrics import stats
    r={};arrays={}
    for domain,idx in [('synthetic',np.arange(D,L)),('paired',None)]:
        x=features(k,idx)
        if idx is not None:
            y=np.load(P/'targets.npz')['truth'][D:L,:,:32]
            mask=np.ones(y.shape[:2],dtype=bool)
        else:y=REAL[:,:,:32];mask=PAIRED['valid']
        results={}
        for mode in ('joint','no6','pure'):
            pred=predict_actions(k,mode,x)
            assert np.isfinite(pred).all() and pred.shape==y.shape
            arrays[domain+'_'+mode]=pred
            vals={name:stats(pred[mask][:,i],y[mask][:,i]) for i,name in enumerate(lab['names'])}
            active=[v for v in vals.values() if v['active']>0]
            rr=dict(macro=float(np.mean([v['f1'] for v in active])),mae=float(abs(pred[mask]-y[mask]).mean()),actions=vals)
            results[mode]=rr
            print(k,domain,mode,round(rr['macro'],5),round(rr['mae'],5),vals['hip_twist']['f1'],vals['chest_twist']['f1'],flush=True)
        r[domain]=results
        del x
    np.savez(CACHE/f'focus_{k}.npz',**arrays)
    (OUT/f'{k}.json').write_text(json.dumps(r,indent=2,allow_nan=False))

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        keys=['legacy'] if sys.argv[1]=='legacy' else list(sys.argv[1])
        for k in keys:
            if '--evaluate' not in sys.argv:fit_actions(k,pre_only='--pre' in sys.argv)
            if '--pre' not in sys.argv:evaluate_actions(k)
