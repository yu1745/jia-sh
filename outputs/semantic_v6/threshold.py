"""Diagnostic only. Fit one global threshold per model on the development set."""
from benchmark import load_head,Head,torch,features,truth,REAL,PAIRED,D,L,HERE,np,json
from train import N

def measure(q,t,mask,threshold):
    y=t[mask]
    z=q[mask]
    pos=abs(y)>=.35
    fire=abs(z)>=threshold
    hit=pos&fire&(y*z>0)
    quiet=abs(y)<.1
    support=pos.any(0)
    f=2*hit.sum(0)/np.maximum(1,pos.sum(0)+fire.sum(0))
    return dict(macro=float(f[support].mean()),precision=float(hit.sum()/fire.sum()),
                recall=float(hit.sum()/pos.sum()),quiet_fp=float((fire&quiet).sum()/quiet.sum()),
                hip=float(f[13]) if support[13] else None)

@torch.inference_mode()
def run():
    nets={'no6':load_head('c40.pt',Head),'v6':load_head('v6.pt')}
    report={}
    for domain,idx in [('dev',np.arange(N,D)),('synthetic',np.arange(D,L)),('paired',None)]:
        x=features('C',idx)
        if idx is None:t,mask=REAL[:,:,:32],PAIRED['valid']
        else:t=truth[idx,:,:32];mask=np.ones(t.shape[:2],bool)
        for tag,net in nets.items():
            q=torch.cat([net(b.cuda())[0] for b in x.split(16)]).cpu().numpy()
            if domain=='dev':
                grid=[(measure(q,t,mask,i/100)['macro'],i/100) for i in range(10,61)]
                report[tag]=dict(threshold=max(grid)[1],grid=grid)
            v=report[tag]
            v[domain]=measure(q,t,mask,v['threshold'])
            print(domain,tag,v['threshold'],v[domain])
        del x
    (HERE/'threshold.json').write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':run()
