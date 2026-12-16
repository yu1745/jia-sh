from train import *
V4=O/'semantic_v4'
cfg=json.loads((V4/'seeds_v4.json').read_text(encoding='utf8'))
mix=np.array([v['mix'] for v in cfg['rules'].values()])
assert np.array_equal(list(cfg['rules']),lab['names'])
def combine(x,n,starts):
    w=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
    p=np.zeros((n,x.shape[2]));total=np.zeros((n,1))
    for k,i in enumerate(starts):
        p[i:i+240]+=x[k]*w
        total[i:i+240]+=w
    assert total.min()>0
    return gaussian_filter1d(p/total,1.3,axis=0)
def decode(q,base):
    f,l,z,r,p,w=np.moveaxis(q@mix,-1,0)
    s,c=np.sin(np.deg2rad(base)),np.cos(np.deg2rad(base))
    limits=[1.,1.,1.,48.,85.]
    m=np.stack([f*c-l*s,f*s+l*c,z,r,p],-1)
    return np.concatenate([np.clip(m,-np.array(limits),limits),(base+w)[...,None]],-1)
def merge(orig,axes,x):
    base=axes[...,5]-(orig@mix)[...,5]
    assert np.max(abs(decode(orig,base)-axes))<.001
    q=orig.copy();q[...,channels]=x[...,:6]
    return q,decode(q,base)
def save(name,q,a,x,**extra):
    new,axes=merge(q,a,x)
    np.savez(H/f'real/{name}.npz',strength=new,axes=axes,names=lab['names'],relative_x=x[:,6],**extra)
def stats(a,b):
    p,t=a.ravel(),b.ravel()
    f,g=abs(p)>=.35,abs(t)>=.35
    hit=(f&g&(p*t>0)).sum()
    return dict(f1=float(2*hit/max(f.sum()+g.sum(),1)),mae=float(abs(p-t).mean()),corr=float(np.corrcoef(p,t)[0,1]),
      quiet_fp=float(f[abs(t)<.1].mean()),pred=int(f.sum()),active=int(g.sum()),hit=int(hit))
def assess(net):
    out={}
    base=np.load(V4/'prediction.npz')
    assert np.array_equal(base['ids'],lab['ids'][D:])
    q,a=base['q'],base['pred']
    feat=np.load(P/'features.npy',mmap_mode='r')
    def read(index):return predict(net,torch.from_numpy(feat[index].copy())).cpu().numpy()
    z=read(slice(D,len(ids)))
    t=lab['labels'][D:]
    new,b=merge(q,a,z)
    for name,val,axes in [('V4',q,a),('local',new,b)]:
        m={k:stats(val[:,:,i],t[:,:,i]) for k,i in zip(keys,channels)}
        e=axes-t[:,:,-6:];e[:,:,5]=(e[:,:,5]+180)%360-180
        out[name]=dict(metrics=m,axes_mae=abs(e).mean((0,1)).tolist())
        print(name,{k:round(v['f1'],3) for k,v in m.items()})
    aux=np.load(P/'relative.npy')
    out['relative_x']=stats(z[:,:,6],aux[D:len(ids)])
    out['relative_context']={}
    side,twist,chest=map(abs,[t[:,:,2],t[:,:,13],t[:,:,0]])
    for key,sel in [('hip_side',side>=.35),('hip_twist',twist>=.35),
                    ('chest_side_hip_side_quiet',(side<.1)&(chest>=.35)),
                    ('both_side_quiet',(side<.1)&(chest<.1))]:
        out['relative_context'][key]=dict(n=int(sel.sum()),
            predicted=float((abs(z[:,:,6][sel])>=.35).mean()),
            target=float((abs(aux[D:len(ids)][sel])>=.35).mean()))
    print(out['relative_x'])
    np.savez(H/'prediction.npz',q=new,pred=b,relative_x=z[:,:,6],ids=base['ids'],names=lab['names'])
    (H/'real').mkdir(exist_ok=True)
    s=np.load(W/'semantic_v4/samples_v4.npz')
    idx=[rows.index(i) for i in s['rows']]
    for i,k,r,oq,oa in zip(s['rows'],idx,read(idx),s['q'],s['axes']):
        save(f'row{i}',oq,oa,r,relative_target=aux[k])
    out['real']={}
    for name in real:
        ref=np.load(V4/f'real/{name}.npz')
        q=ref['strength'];starts=ref['starts']
        y=predict(net,torch.from_numpy(np.load(P/f'{name}.npy'))).cpu().numpy()
        x=combine(y,len(q),starts)
        save(name,q,ref['axes'],x,starts=starts)
        u=np.column_stack([q[:,channels],x])
        m=dict(over_035=(abs(u)>=.35).sum(0).tolist(),abs_avg=abs(u).mean(0).tolist())
        if name=='hip':
            for lo,hi in [(3,10),(11,16.5),(20,24),(27,32)]:
                w=u[round(lo*30):round(hi*30)]
                m[str(lo)]=abs(w).mean(0).tolist()
                print(lo,np.round(np.array(m[str(lo)])[[0,1,6,7,12]],3))
        if name=='occlusion':
            for lo,hi,peak,sign in [(267,292,285,-1),(292,321,315,1),(1455,1476,1470,1),(1476,1490,1485,-1),(2165,2186,2180,-1)]:
                w=u[lo:hi]
                k=int(abs(w[:,-1]).argmax())
                m[str(lo)]=dict(peak_abs=abs(w).max(0).tolist(),annotated_peak=u[peak].tolist(),mean=w.mean(0).tolist(),direction=sign,
                    annotated_frame=peak,relative_abs_peak_frame=lo+k,relative_at_abs_peak=float(w[k,-1]))
                print(lo,sign,np.round(u[peak,[0,1,6,7,12]],3),'rel range',np.round([w[:,-1].min(),w[:,-1].max()],3))
        out['real'][name]=m
    out['real_columns']=['V4_'+k for k in keys[:6]]+keys
    out['selected']=max(json.loads((H/'history.json').read_text()),key=lambda r:r['score'])['step']
    (H/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':
    net=Local()
    net.load_state_dict(torch.load(H/'best.pt',map_location='cpu',weights_only=True))
    assess(net.cuda())
