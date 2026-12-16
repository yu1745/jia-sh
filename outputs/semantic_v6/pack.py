"""Remove training-only tensors, attach train-split normalizers, and check export parity."""
from model import *
import hashlib,json
sys.path.insert(0,str(PROJECT/'checkpoint'))
import reproduce

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pack():
    source=json.loads((PROJECT/'versions/time-v5-c-no6.json').read_text())['weights'][0]
    ckpt=PROJECT/source['archive']
    assert digest(ckpt)==source['sha256']
    state=torch.load(ckpt,weights_only=True,map_location='cpu')
    assert all(not k.startswith('six.') for k in state)
    labels=np.load(PROJECT/'work/semantic_v4/labels.npz')
    n=int(labels['train_end'])
    assert n==1196
    y=labels['labels'][:n,:,:32]
    head=Head()
    slim={k:v for k,v in state.items() if k in head.state_dict()}
    for key in ('actions.2.weight','actions.2.bias'):
        v=slim[key]
        slim[key]=v.view(4,38,*v.shape[1:])[:,[*range(32),36,37]].reshape(136,*v.shape[1:]).clone()
    slim['center']=torch.tensor(y.mean((0,1),dtype=np.float64).astype('f'))
    slim['scale']=torch.tensor(y.std((0,1),dtype=np.float64).astype('f').clip(.02))
    head.load_state_dict(slim)
    core=reproduce.core()
    bundle=dict(format='c40-1',names=labels['names'].tolist(),head=slim,
                encoder={k:v.cpu() for k,v in core.state_dict().items()})
    WEIGHTS.parent.mkdir(parents=True,exist_ok=True)
    tmp=WEIGHTS.with_suffix('.partial')
    torch.save(bundle,tmp)
    del core,bundle
    torch.cuda.empty_cache()
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        enc,head,names=load(tmp)
        f=enc.run(np.load(PROJECT/'work/factorial_v5/check0.npy'))[0]
        cached=np.load(PROJECT/'cache/runs/temporal_v5/C/0.npy')
        cos=float(torch.nn.functional.cosine_similarity(torch.tensor(f).float(),torch.tensor(cached).float(),dim=-1).mean())
        assert cos>.9999,cos
        buf=PROJECT/'cache/runs/temporal_v5'
        target=np.load(buf/'focus_C.npz')['paired_no6']
        feats=np.stack([np.load(buf/f'C/real{i}.npy') for i in range(len(target))])
        output=torch.cat([head(b.cuda())[0] for b in torch.tensor(feats).split(16)]).cpu().numpy()
        err=np.abs(output-target)
        assert err.max()<.0001,err.max()
    tmp.replace(WEIGHTS)
    info=dict(format='c40-1',sha256=digest(WEIGHTS),original=source['sha256'],bytes=WEIGHTS.stat().st_size,
              names=names,parity_windows=len(target),max_abs=float(err.max()),rgb_cosine=cos)
    (HERE/'export.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':pack()
