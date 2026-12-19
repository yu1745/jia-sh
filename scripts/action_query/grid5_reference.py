"""Re-render a predetermined test subset for the earlier deployed raw-RGB pipelines."""
from grid5_model import load,TASKS,predict,torch,np,read,OUT,SAVE,model,seeds,raw,atomic
from grid5_data import STORE,location,labels
from dance_batch_features import inputs
from primitive_bank import draw,replay
from natural import Renderer
from unified_fit import Unified
from unified_data import encode,encoder
from roll8_grid import pool
from roll_v4_visibility import Model,forward,convert,combine,reproduce,root
import cv2,io,sys

def subset():
    rng=np.random.default_rng(907136)
    dance=rng.choice(256,32,replace=False)
    pairs=np.arange(8)+8*rng.integers(0,4,(2,8))
    # Sample two independent score instances for each of the eight study slots.
    for j in range(8):
        if pairs[0,j]==pairs[1,j]:pairs[1,j]=(pairs[1,j]+8)%32
    return np.r_[dance,256+(2*pairs.reshape(-1,1)+np.arange(2)).flatten()]

def frames(ren,i,schedule):
    if i<256:
        j=schedule[i]
        row=inputs(j)[0]
        with np.load(location(j,'features')) as a:x=a['x']
    else:
        pair,k=divmod(i-256,2)
        desc=read(SAVE/'scores'/'test'/f'{pair:04d}.json')
        row=replay(dict(plan=desc['plans'][k],appearance=desc['appearance']))
        j=desc['job']
        with np.load(io.BytesIO((STORE/'pairs/test'/f'{pair:04d}.npz').read_bytes())) as a:x=a['x'][k]
    rgb=np.concatenate(list(draw(ren,row,bottom=j['bottom'])))
    assert rgb.shape==(240,384,224,3)
    return rgb,x

@torch.inference_mode()
def run():
    torch.set_num_threads(3);cv2.setNumThreads(1)
    net=Model()
    net.load_state_dict(torch.load(root/'outputs/semantic_v4/best.pt',map_location='cpu',weights_only=True))
    net.cuda().eval()
    unified=[]
    for seed in seeds:
        u=Unified(seed)
        u.load_state_dict(torch.load(SAVE.parent/'roll8'/f'net{seed}.pt',map_location='cpu',weights_only=True))
        unified.append(u.eval().cuda())
    rg=[model('roll',s,True).cuda().eval() for s in seeds]
    schedule=read(OUT/'plan.json')['jobs']['test']
    ren=Renderer(indoor=True)
    old=reproduce.core();new=encoder()
    revised={k:[load(k,s) for s in seeds] for k in TASKS[:5]}
    print('loaded reference models',flush=True)
    ids=subset()
    directory=STORE/'matched_grid5'
    directory.mkdir(exist_ok=True,parents=True)
    pred=[];scores=[];paired=[]
    try:
        for j,i in enumerate(ids):
            path=directory/f'{i}.npz'
            if not path.exists():
                rgb,x=frames(ren,int(i),schedule)
                z=encode(new,rgb)[None]
                # Check that a full-rate replay matches the sampled input before comparing.
                p=pool(z)[0]
                similarity=float(torch.nn.functional.cosine_similarity(p.float().flatten(),torch.tensor(x,device='cuda').float().flatten(),dim=0))
                assert similarity>.985,(i,similarity)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    act=torch.stack([u(z) for u in unified]).float().mean(0)[0,:,1:].cpu().numpy()
                roll=torch.stack([raw(m,p[None])[0] for m in rg]).mean(0).cpu().numpy()*25
                code=reproduce.features_rgb(old,rgb)
                full=combine(forward(net,code).numpy(),240,np.array([0]))
                _,angles=convert(torch.tensor(full,dtype=torch.float32))
                est=np.column_stack([angles[:,4],angles[:,5],roll,act])
                assert est.shape==(240,5) and np.isfinite(est).all()
                tmp=path.with_suffix('.tmp.npz')
                on_same_frames=np.stack([predict(k,m,p[None])[0] for k,m in revised.items()],axis=-1)
                np.savez(tmp,p=est,sim=similarity,revised=on_same_frames)
                tmp.replace(path)
            with np.load(io.BytesIO(path.read_bytes())) as data:
                pred.append(data['p']);paired.append(data['revised']);scores.append(float(data['sim']))
            if not j or (j+1)%8==0:print(j+1,'/',len(ids),'minimum replay cosine',round(min(scores),5),flush=True)
    finally:ren.close()
    np.savez(SAVE/'matched.npz',idx=ids,p=np.stack(pred),cos=scores,revised=np.stack(paired))
if __name__=='__main__':run()
