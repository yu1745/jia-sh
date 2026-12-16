"""Frozen teacher -> the legacy 32 actions. Train split only, no feedback to the teacher."""
from interpret import diagnostics
from corpus import *
import torch
from torch import nn
import torch.nn.functional as F

def linear(x,b,radius):
    ids=torch.arange(60)[:,None]+torch.arange(-radius,radius+1)
    a=x[:,ids.clamp(0,59)].flatten(2)
    a=torch.cat([a,torch.ones_like(a[:,:,:1])],dim=-1)
    train=a[:N].flatten(0,1).double()
    coef=torch.linalg.solve(train.T@train+10*torch.eye(train.shape[1]),train.T@b.flatten(0,1).double()).float()
    return a@coef,coef

def head():
    return nn.Sequential(nn.Conv1d(32,64,5,padding=2,padding_mode='replicate'),nn.GELU(),
                         nn.Conv1d(64,64,5,padding=4,dilation=2,padding_mode='replicate'),nn.GELU(),
                         nn.Conv1d(64,32,1))
def main(x=None,folder=None):
    torch.set_num_threads(3)
    torch.manual_seed(1303)
    if x is None:x=torch.from_numpy(np.load(LOG/'codes.npy',mmap_mode='c')[:L])
    assert x.shape==(L,60,32) and not x.requires_grad
    y=torch.from_numpy(np.load(P/'targets.npz')['truth'][:L,:,:32].copy())
    b=y[:N].reshape(N,60,4,32).mean(2)
    std=b.std((0,1)).clamp_min(.02)
    result={};weights={}
    def report(key,p):
        q=p.clamp(-1,1).repeat_interleave(4,dim=1).detach().numpy()
        test=slice(D,D+65)
        trainout={}
        for name,sl in [('dev',slice(N,D)),('heldout',test)]:
            v=diagnostics(q[sl],y[sl].numpy(),np.ones(q[sl].shape[:2],bool))
            active=[r for r in v.values() if r['positive']]
            trainout[name]=dict(macro=float(np.mean([r['f1'] for r in active])),
                         ap=float(np.mean([r['ap'] for r in active])),actions=v)
        result[key]=trainout
        print(key,round(trainout['heldout']['macro'],4),round(trainout['heldout']['ap'],4),
              [(k,round(v[k]['correlation'] or 0,3),round(v[k]['f1'] or 0,3)) for k in ('hip_twist','chest_twist','arm_up','level','turn')],flush=True)
        dump(LOG/'readout.json' if folder is None else folder/'direct_fit.json',result)
    for r in [0,1,6]:
        key='linear'+str(2*r+1)
        p,w=linear(x,b,r)
        weights[key]=w;report(key,p)
    net=head()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for step in range(1600):
        ix=torch.randint(0,N,(48,))
        q=net(x[ix].transpose(1,2)).transpose(1,2)
        loss=(((q-b[ix])/std)**2).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        opt.param_groups[0]['lr']=.0001+.0029*np.cos(np.pi*step/3200)**2
        opt.step()
    with torch.no_grad():
        weights['tiny13']=net.state_dict()
        report('tiny13',net(x.transpose(1,2)).transpose(1,2))
    torch.save(weights,SAVE/'readout.pt' if folder is None else folder/'direct.pt')
if __name__=='__main__':main()
