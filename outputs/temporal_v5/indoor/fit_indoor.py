"""Keep the archived C40 Pure initialization, training protocol and splits."""
from run import HERE,LOG,SAVE,sys,json
from actions import build,train_phase,torch,np,gc,N,D,L,n
from concurrent.futures import ThreadPoolExecutor

def indoor_features(rows):
    x=torch.empty((len(rows),60,84,768),dtype=torch.float16)
    a=x.numpy()
    def read(pair):
        j,i=pair
        src=np.load(LOG/'C'/f'{i}.npy')
        assert src.shape==a.shape[1:] and src.dtype==a.dtype
        a[j]=src
    with ThreadPoolExecutor(4) as pool:list(pool.map(read,enumerate(rows)))
    return x

def model(stage=None):
    net=build('C','pure',False)
    assert sum(p.numel() for p in net.parameters())==1124032
    if stage:net.load_state_dict(torch.load(SAVE/(stage+'.pt'),map_location='cpu',weights_only=True))
    return net

def main():
    rows=np.r_[0:D,L:n]
    assert len(rows)==1769 and not np.isin(rows,np.arange(D,L)).any()
    SAVE.mkdir(exist_ok=True,parents=True)
    print('Loading',len(rows),'windows. Training',N+n-L,'dev',D-N,flush=True)
    x=indoor_features(rows)
    for second,label,steps in [(False,'pre',2125),(True,'final',1500)]:
        train_phase('C','pure',second,x,folder=SAVE,logs=LOG,
                    factory=lambda resume:model('pre' if resume else None))
        torch.cuda.synchronize()
        stats=json.loads((LOG/f'C_pure_{label}.json').read_text())
        assert stats[-1]['step']==steps
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
