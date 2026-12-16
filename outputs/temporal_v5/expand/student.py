"""RGB -> 32 continuous motion codes. No named actions or six-axis labels in this loss."""
from selection import embed,descriptors
from corpus import *
import gc,time,torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(HERE.parent))
from actions import train_phase,build
from experiment import features,truth,REAL,PAIRED
from focus_analysis import scores
from fit import order as original_order

def stages():
    return [dict(name='w1342',independent=1342,count=0,multiple=1.,extra_views=0)]+json.loads((LOG/'schedule.json').read_text())
def data_rows():
    return recipes+json.loads((LOG/'plan.json').read_text())
def npy(i):
    return BASE/'C'/f'{i}.npy' if i<n else LOG/'features'/f'{i-n}.npy'
def load(rows):
    x=torch.empty((len(rows),60,84,768),dtype=torch.float16)
    a=x.numpy()
    def read(pair):
        j,i=pair
        src=np.load(npy(i))
        assert src.shape==a.shape[1:] and src.dtype==a.dtype
        a[j]=src
    with ThreadPoolExecutor(4) as pool:list(pool.map(read,enumerate(rows)))
    return x
def codes():
    target=LOG/'codes.npy'
    if not target.exists():
        rows=data_rows()
        allcodes=embed(rows).transpose(0,2,1,3).reshape(len(rows),60,32).copy()
        assert np.isfinite(allcodes).all()
        lookup={}
        for i,c in enumerate(rows):
            j=lookup.setdefault((c['id'],c['start']),i)
            assert np.allclose(allcodes[j],allcodes[i],atol=2e-5)
        np.save(LOG/'codes.partial.npy',allcodes)
        (LOG/'codes.partial.npy').replace(target)
    return torch.from_numpy(np.load(target))

class Set:
    def __init__(self,total,x):
        self.x=x
        self.targets=codes()[np.r_[0:D,L:n+total]]
        self.pool=ThreadPoolExecutor(5)
        # Keep the original three-to-one mix. An added view enters the extra pool.
        plan=data_rows()[n:n+total]
        self.primary=np.r_[0:N,[D+n-L+i for i,c in enumerate(plan) if c['variant']<10]].astype(int)
        self.extra=np.r_[D:D+n-L,[D+n-L+i for i,c in enumerate(plan) if c['variant']>=10]].astype(int)
        self.total=total
        assert set(self.primary).isdisjoint(self.extra)
        assert sorted([*self.primary,*self.extra])==list(range(N))+list(range(D,len(self.targets)))
    def order(self,second,steps):
        if self.total==0:return original_order(second,steps)
        rng=np.random.default_rng(1303)
        def rows(ids,b):
            return np.concatenate([rng.permutation(ids) for _ in range(steps*b//len(ids)+1)])[:steps*b].reshape(steps,b)
        return np.column_stack([rows(self.primary,12),rows(self.extra,4)]) if second else rows(self.primary,16)
    def gather(self,ix,out):
        if not self.total:
            torch.index_select(self.x,0,torch.from_numpy(ix),out=out)
            return
        a=out.numpy()
        def copy(pair):
            slot,i=pair
            if i<len(self.x):a[slot]=self.x[i].numpy()
            else:a[slot]=np.load(npy(i+L-D))
        list(self.pool.map(copy,enumerate(ix)))

def make(size,path=None):
    if size=='S':net=build('C','pure',False)
    else:
        sys.path.insert(0,str(O/'semantic_v6/scale'))
        from sweep import build as scaled
        net=scaled(size)
    # Replace historical semantic output normalizers with the teacher's code scale.
    net.center.zero_();net.scale.fill_(.25)
    if path:net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net

def fit(stage,size,folder):
    if (folder/'final.pt').exists():return
    rows=np.r_[0:D,L:n]
    if stage['count']<=1800:rows=np.r_[rows,n:n+stage['count']]
    x=load(rows)
    ds=Set(stage['count'],x)
    print('Train',size,stage,len(ds.primary),len(ds.extra),flush=True)
    for second in (False,True):
        train_phase(size,'pure',second,x,folder=folder,logs=folder,continuous=ds,
                    factory=lambda resume:make(size,folder/'pre.pt' if resume else None))
        torch.cuda.synchronize()
        gc.collect();torch.cuda.empty_cache()
    ds.pool.shutdown()

def cos(a,b):
    return float(torch.nn.functional.cosine_similarity(a,b,dim=-1).mean())

def decoded(z,coef):
    v=torch.cat([z,z.roll(1,1),z.roll(-1,1),torch.ones_like(z[:,:,:1])],dim=-1)
    v[:,0,32:64]=z[:,0];v[:,-1,64:96]=z[:,-1]
    if coef is None:return v
    return (v@coef).repeat_interleave(4,dim=1).clamp(-1,1).numpy()

def probe(t):
    # Frozen, train-only linear readout for downstream comparisons. No gradients.
    a=decoded(t[:N],None).flatten(0,1).double()
    b=torch.from_numpy(truth[:N,:,:32]).view(N,60,4,32).mean(2).flatten(0,1).double()
    return torch.linalg.solve(a.T@a+10*torch.eye(a.shape[1]),a.T@b).float()

@torch.inference_mode()
def evaluate(stage,size,folder):
    net=make(size,folder/'final.pt').cuda().eval()
    def infer(x):
        return torch.cat([net(b.cuda(),standardized=True).cpu() for b in x.split(16)]).reshape(len(x),60,4,32).mean(2)
    t=codes()
    coef=probe(t)
    info=dict(stage=stage,size=size,params=sum(p.numel() for p in net.parameters()))
    for domain in ('indoor','curtain','real'):
        if domain=='real':
            a=infer(features('C'))
            y,mask,ids=REAL[:,:,:32],PAIRED['valid'],PAIRED['seq']
        else:
            idx=np.arange(D,L)
            y=truth[idx,:,:32];mask=np.ones(y.shape[:2],bool);ids=lab['ids'][idx]
            a=infer(load(idx) if domain=='indoor' else features('C',idx))
        q=decoded(a,coef)
        r,_,_=scores(q.astype(float),y,mask,ids)
        rec={key:float(v[0]) for key,v in r.items()}
        if domain!='real':
            z=t[D:L]
            rec.update(token_mae=float((a-z).abs().mean()),mean_baseline=float(z.abs().mean()),
                       cosine=cos(a,z),velocity_cosine=cos(a.diff(dim=1),z.diff(dim=1)),
                       cross_view=cos(a[:65],a[65:130]))
            ds=lambda h:descriptors(h.reshape(len(h),60,4,8).transpose(1,2).numpy())
            sim=ds(a)@ds(z[:65]).T
            assert np.array_equal(ids,np.tile(ids[:65],3))
            rec['retrieval_top1']=float((sim.argmax(1)==torch.arange(195)%65).float().mean())
        info[domain]=rec
        print(domain,rec,flush=True)
    dump(folder/'metrics.json',info)

def main():
    torch.set_num_threads(4)
    if sys.argv[1]=='codes':codes();return
    stage=stages()[int(sys.argv[1])]
    size=sys.argv[2]
    folder=SAVE/(stage['name']+'_'+size)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(stage,size,folder)
        gc.collect();torch.cuda.empty_cache()
        evaluate(stage,size,folder)
        if (SAVE/'readout.pt').exists():
            from decode_student import run
            run(int(sys.argv[1]),size)
            # Only after the fixed-step checkpoint is complete. Frozen student,
            # fixed original supervised subset for every data size.
            from direct import extract
            import readout
            x=extract(folder,size).clone()
            readout.main(x,folder)
            run(int(sys.argv[1]),size,True)
if __name__=='__main__':main()
