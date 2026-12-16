"""Cross-fit RGB models on 6 choreographies and predict the other 3. Equal weight per choreography."""
from evaluate_rgb import *
def avg(x,mask):
    return float(x[mask].mean())
def attrs(x):
    # Unit segment directions only. Dynamic arm reach relative to shoulders is independent of root travel.
    b=F.normalize(x,dim=-1)
    left=b[:,:,8];up=b[:,:,10]
    fore=F.normalize(torch.cross(left,up,dim=-1),dim=-1)
    up=F.normalize(torch.cross(fore,left,dim=-1),dim=-1)
    distal=.55*b[:,:,:2]+.45*b[:,:,2:4]
    arm=torch.stack([(distal*left[:,:,None]).sum(-1),(distal*up[:,:,None]).sum(-1)],-1)
    leg=angles(b[:,:,4:6],b[:,:,6:8])
    yaw=torch.atan2(-b[:,:,9,2],b[:,:,9,0]).rad2deg()
    # Deflection relative to the local mean over roughly 0.8s.
    a=arm.reshape(len(x),240,4).transpose(1,2)
    a=a-F.avg_pool1d(F.pad(a,(12,12),mode='replicate'),25,1)
    return yaw,leg,arm,a.transpose(1,2)
def part(q,z,j,v):
    with torch.no_grad():
        y=q.decode(z)
        gt=directions(j)
        ref=q.tokens(gt)
        valid=v.reshape(len(j),60,4).all(2)
        py,pk,pa,pp=attrs(y);gy,gk,ga,gp=attrs(gt)
        ang=angles(y,gt)
        dev=(z-ref)
        common=valid.all(0)
        def dyn(t):
            t=t[:,common]
            return F.normalize((t-t.mean(1,keepdim=True)).flatten(1),dim=-1)
        sim=dyn(z)@dyn(ref).T
        result=dict(angles=avg(ang,v),arms=avg(ang[:,:,:4],v),trunk=avg(ang[:,:,8:],v),
                    hip_yaw=avg(((py-gy+180)%360-180).abs(),v),knee=avg(abs(pk-gk),v),
                    hand_reach=avg(abs(pa-ga),v),swing=avg(abs(pp-gp),v),
                    token=avg(dev.square(),valid),velocity=avg((dev[:,1:]-dev[:,:-1]).square(),valid[:,1:]&valid[:,:-1]),
                    retrieval=int((sim.argmax(1)==torch.arange(len(j),device=D)).sum()),
                    common_tokens=int(common.sum()),dynamic_cos=float(sim.diagonal().mean()))
        return result
@torch.inference_mode()
def run(pca=False,seeds=(125,515,918)):
    j,xy,c,v,src,good,seq,keys=paired()
    q=frozen('teacher.pt')
    prefix='pca_' if pca else ''
    data=np.load(P/('paired_rgb_pca.npz' if pca else 'paired_rgb.npz'))
    assert np.array_equal(keys,data['keys'])
    x=torch.tensor(data['rgb'],device=D)
    out={}
    def evaluate(z):
        return [part(q,z[seq==i],j[seq==i],v[seq==i]) for i in range(1,10)]
    out['pose']=[evaluate(load2('robust.pt')(inputs2(xy,c)))]
    for mode in ('synth','pseudo','sensor','shuffled','relative','all','limited','few','hybrid'):
        rows=[]
        for seed in seeds:
            z=torch.zeros(len(j),60,48,device=D)
            for f in range(3):
                idx=(seq-1)%3==f
                name=('' if mode=='synth' else f'fold{f}_')+prefix+f'rgb_{mode}_{seed}'
                if not (HERE/(name+'.json')).exists():break
                meta=json.loads((HERE/(name+'.json')).read_text())
                if meta['log'][-1]['step']!=2400:break
                if mode!='synth':assert meta['args']['fold']==f
                z[idx]=load_rgb(name)(x[idx])
            else:rows.append(evaluate(z))
        if rows:out[mode]=rows
    summary={}
    for mode,rows in out.items():
        stats={}
        for metric in rows[0][0]:
            vals=np.array([[r[metric] for r in seed] for seed in rows])
            stats[metric]=dict(mean=float(vals.mean()),std_across_seeds=float(vals.mean(1).std()),per_seq=vals.mean(0).round(5).tolist())
        summary[mode]=stats
        print(mode,len(rows),[round(stats[key]['mean'],4) for key in ('angles','arms','hip_yaw','knee','hand_reach','swing','token','velocity','dynamic_cos','retrieval')])
    (HERE/(prefix+'cross_validation.json')).write_text(json.dumps(dict(summary=summary,raw=out),indent=2,allow_nan=False))
if __name__=='__main__':run('pca' in sys.argv)
