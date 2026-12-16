"""Paired held-out video evaluation and disjoint rendered controls. No model selection."""
from train_rgb import *
def score(m,z,j,v):
    y=m.decode(z)
    d=directions(j)
    a=angles(y,d)
    q=m.tokens(d)
    mask=v.reshape(len(z),60,4).all(2)
    ea=(z-q).square().mean(-1)
    da=(change(z)-change(q)).square().mean(-1)
    use=mask[:,1:]&mask[:,:-1]
    result=dict(n_clips=len(v),frames=int(v.sum()),mae=float(a[v].mean()),arms=float(a[:,:,:4][v].mean()),
         legs=float(a[:,:,4:8][v].mean()),trunk=float(a[:,:,8:][v].mean()),depth_direction=float((y[...,2]-d[...,2]).abs()[v].mean()),
         mse=float(ea[mask].mean()),delta_mse=float(da[:,1:][use].mean()),cos=float(F.cosine_similarity(z,q,dim=-1)[mask].mean()),
         shifted_cos=float(F.cosine_similarity(z,q.roll(15,1),dim=-1)[mask & mask.roll(15,1)].mean()))
    # Remove static clip average; use only the intersection of valid times to avoid matching by duration.
    common=mask.all(0)
    def motion(t):
        t=t[:,common]
        return F.normalize((t-t.mean(1,keepdim=True)).flatten(1),dim=-1)
    result['common_tokens']=int(common.sum())
    if int(common.sum())>=4:
        sim=motion(z)@motion(q).T
        result['dynamic_cos']=float(sim.diagonal().mean())
        result['retrieved']=int((sim.argmax(1)==torch.arange(len(z),device=D)).sum())
    result['each']=[round(float(ai[vi].mean()),3) for ai,vi in zip(a,v)]
    return result
@torch.inference_mode()
def run():
    j,xy,c,v,src,good,seq,keys=paired()
    pairs=np.load(P/'paired_rgb.npz')
    r=torch.tensor(pairs['rgb'],device=D)
    s=torch.tensor(np.load(P/'rgb.npy',mmap_mode='r')[1806:],device=D)
    sj=semantic_motion()[-65:].repeat(3,1,1,1)
    sv=torch.ones_like(sj[:,:,0,0],dtype=torch.bool)
    out={}
    for suffix in ('','_mix'):
        m=frozen('teacher'+suffix+'.pt')
        pose=load2('robust'+suffix+'.pt')
        def test(z):
            return {k:score(m,z[ix],j[ix],v[ix]) for k,ix in [('dev',seq==7),('test',seq>=8),('side',seq==8),('front',seq==9)]}
        out['pose'+suffix]=test(pose(inputs2(xy,c)))
        for f in sorted(HERE.glob('rgb_*.json')):
            a=json.loads(f.read_text())
            if not 'args' in a or a['args']['suffix']!=suffix or a['log'][-1]['step']<a['args']['steps']:continue
            student=load_rgb(f.stem)
            row=test(student(r))
            row['synthetic']=score(m,torch.cat([student(batch) for batch in s.split(48)]),sj,sv)
            row['synthetic'].pop('each')
            row['best_dev_step']=min(a['log'],key=lambda x:x['dev'])['step']
            out[f.stem]=row
    (HERE/'visual_test.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    combined={}
    for name in sorted(set(k.rsplit('_',1)[0] for k in out if k.startswith('rgb_'))):
        subset=[r for k,r in out.items() if k.rsplit('_',1)[0]==name]
        summary={}
        for g in ('synthetic','test','side','front','dev'):
            for key in ('mae','arms','trunk','mse','delta_mse','dynamic_cos','retrieved'):
                if key not in subset[0][g]:continue
                vals=[s[g][key] for s in subset]
                summary[g+'_'+key]=[round(float(np.mean(vals)),5),round(float(np.std(vals)),5)]
        summary['seeds']=len(subset)
        combined[name]=summary
        print(name,len(subset),[round(summary[k][0],3) for k in ('synthetic_mae','test_mae','side_mae','front_mae','test_arms','test_mse','test_delta_mse')])
    (HERE/'visual_summary.json').write_text(json.dumps(combined,indent=2))
if __name__=='__main__':run()
