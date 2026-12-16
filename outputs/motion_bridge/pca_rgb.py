"""An alternative frozen representation with no v2 supervised grid. PCA is fit on synthetic train only."""
from cache_rgb import *
@torch.inference_mode()
def fit():
    torch.set_float32_matmul_precision('high')
    ix=np.load(W/'semantic_proto/labels.npz')['idx'][:1764:8]
    total=torch.zeros(768,device=D)
    second=torch.zeros((768,768),device=D)
    n=0
    for i in range(0,len(ix),16):
        a=read(ix[i:i+16])[:,::4].cuda().float().reshape(-1,768)
        total+=a.sum(0);second+=a.T@a;n+=len(a)
    mu=total/n
    cov=second/n-mu[:,None]*mu[None,:]
    u,v=torch.linalg.eigh(cov.double().cpu())
    proj=(v[:,-160:].flip(1)/u[-160:].flip(0).pow(.35)).float()
    print('explained',float(u[-48:].sum()/u.sum()),float(u[-160:].sum()/u.sum()))
    torch.save(dict(mean=mu.cpu(),projection=proj),HERE/'pca.pt')
    return mu,proj.cuda()
from arm_head import compress
@torch.inference_mode()
def run():
    mu,proj=fit()
    ix=np.load(W/'semantic_proto/labels.npz')['idx']
    blocks=[]
    for i in range(0,len(ix),16):
        blocks.append(compress(read(ix[i:i+16]).cuda(),mu,proj))
        if i%400==0:print(i,flush=True)
    np.save(P/'rgb_pca.npy',np.concatenate(blocks))
    enc=v2.core()
    files=sorted((P/'clips').glob('*.npy'))
    out=[];keys=[]
    for f in files:
        z=v2.features_rgb(enc,np.load(f))
        out.append(compress(z,mu,proj))
        keys.append(f.stem)
    assert len(out)==63
    np.savez(P/'paired_rgb_pca.npz',rgb=np.concatenate(out),keys=keys)
if __name__=='__main__':run()
