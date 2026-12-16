"""Fixed-frustum depth adaptation, frozen test motion 15, one GPU. Keeps every row."""
from multiview import *
from visual_depth import VisualDepth,infer as estimate
from temporal_ref import correct
import os,json
base=W/'fovtrain'
def bank():
    rows=[];missing=0;outside=0
    for p in sorted(base.glob('*.npz')):
        if '.part.' in p.name:continue
        assert int(p.stem.split('_')[0]) in TRAIN
        a=np.load(p)
        z=a['z'];b=a['box'];vis=a['visible'];det=a['scores']>0
        missing+=int((~det).sum());outside+=int((~vis.any(1)).sum())
        # Missing measurements use zeros and a detection mask. Temporal context and targets remain.
        x=dt.ray(z[:,:,:2],b);x[~det]=0
        rows.append((x,z[:,:,2],a['truth'][:,-1:],a['v'],det[:,None]))
    print('windows',len(rows),'no detector',missing,'no projected landmarks',outside,flush=True)
    assert len(rows)==72
    for k in TRAIN:
        for j in range(8):
            for v in range(2):
                x,s,_,_,d,feat=read(k,j,v)
                rows.append((x,s,d,feat,np.ones((25,1))))
    return [torch.tensor(np.stack(t),device=DEVICE,dtype=torch.float16 if i==3 else torch.float32) for i,t in enumerate(zip(*rows))]
def run():
    torch.manual_seed(945)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(3)
    X,S,D,V,M=bank()
    net=VisualDepth().cuda()
    net.load_state_dict(torch.load(HERE/'depth_visual.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.03,capturable=True,fused=True)
    B=32
    t=torch.linspace(-1,1,25,device='cuda')[None,:,None]
    def rand():return torch.rand(B,1,1,device='cuda')*2-1
    def step():
        opt.zero_grad(set_to_none=True)
        a=torch.randint(72,(16,),device='cuda')
        b=torch.randint(72,len(X),(16,),device='cuda')
        ix=torch.cat((a,b))
        x,s,d,v,mask=X[ix],S[ix],D[ix],V[ix].float(),M[ix]
        tgt=d+rand()*1.25+rand()**3*1.1*t+rand()**5*.42*torch.sin(t*4+rand()*3)
        x=x*(d/tgt).unsqueeze(-1)
        x=x+torch.cat([rand()*.05,rand()*.004],-1).unsqueeze(2)+torch.randn_like(x)*.00055
        y=net(x*mask.unsqueeze(-1),(s+torch.randn_like(s)*.025)*mask,v,mask)
        e=y-tgt
        weights=.2+.8*mask
        loss=(weights*(.35*e.abs()+(e-e.mean(1,keepdim=True)).abs())).mean()+1.2*e.diff(dim=1).abs().mean()+.45*(e[:,6:]-e[:,:-6]).abs().mean()+.25*(y.std(1)-tgt.std(1)).abs().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return loss.detach()
    for _ in range(10):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for i in range(11,1201):
        g.replay()
        if i in (100,300,600,1200):
            assert torch.isfinite(loss)
            print('step',i,'loss',loss.item(),'steps/s',(i-10)/(time.perf_counter()-start),flush=True)
            torch.save(net.state_dict(),W/f'fov_{i}.pt')
    return net
def evaluate():
    files=sorted(p for p in (W/'fixedfov').glob('*.npz') if p.name.count('.')==1)
    rows=[]
    for i in [0,100,300,600,1200]:
        m=VisualDepth()
        m.load_state_dict(torch.load(W/f'fov_{i}.pt' if i else HERE/'depth_visual.pt',map_location='cpu',weights_only=True));m.eval()
        for path in files:
            d=np.load(path);z=d['z'];b=d['box'];v=d['v'];scores=d['scores']
            assert np.all(scores>0)
            x,_,_=correct(z,b,-estimate(z,b,v,model=m),scores)
            t=-d['xyz'][:,2]
            if i==0:assert np.allclose(x,np.load(path.with_suffix('.eval.npz'))['pred'][:,0],atol=.0002)
            f,s,bottom=map(int,path.stem.split('_'))
            rows.append([i,f,s,bottom,abs(x-t).mean(),np.ptp(t),np.ptp(x),abs(np.diff(x-t)).mean()])
            if i==1200:np.save(path.with_suffix('.adapted.npy'),x)
        print(i,[(b,round(float(np.mean([r[4] for r in rows if r[0]==i and r[3]==b])),3)) for b in (560,507,462,436,410)],flush=True)
    with open(HERE/'fov_depth.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('step start side bottom mae true_span pred_span delta_mae'.split());w.writerows(rows)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):run()
    torch.cuda.synchronize();evaluate()

