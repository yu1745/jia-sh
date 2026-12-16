"""Cross-source semantic diagnostic. No annotation is ever used to train or fit a projection."""
from compare import *
from diagnose import keypoints
def groups():
    pos=[]
    for table in ('annotations.csv','extra.csv'):
        with (audit.A/table).open(encoding='utf-8-sig') as file:
            for r in audit.csv.DictReader(file):
                if r['status']!='present' or r['confidence']!='high' or r['direction']=='opposing':continue
                if r['action'] not in ['arm_side','arm_up','upper_side','turn']:continue
                r['group']='same_bv' if r['source'] in ('first','second') else r['source']
                pos.append(r)
    return pos
def compare(z,rows):
    # For each query, a same-direction candidate and an opposite-direction candidate
    # MUST come from the same other recording. A single-pair rank statistic, not accuracy.
    z=F.normalize(z.float().flatten(1),dim=1)
    sim=(z@z.T).cpu().numpy()
    summary={}
    for act in ('arm_side','arm_up','upper_side','turn'):
        values=[]
        for i,r in enumerate(rows):
            if r['action']!=act:continue
            groups=[]
            for g in ['same_bv','wide','occlusion']:
                if g==r['group']:continue
                cand=[j for j,t in enumerate(rows) if t['action']==act and t['group']==g]
                same=[j for j in cand if rows[j]['direction']==r['direction']]
                other=[j for j in cand if j not in same]
                if not same or not other:continue
                diff=sim[i,same,None]-sim[i,other]
                groups.append(float((diff>0).mean()+.5*(diff==0).mean()))
            if groups:values.append([r['id'],np.mean(groups)])
        if values:summary[act]=dict(n=len(values),rank=float(np.mean([r[1] for r in values])),items=values)
    return summary
def descriptor(z,starts,n):
    # Interpolate back to 30 Hz before Hann blending. Compare an absolute peak
    # to the local change from the preceding and following 0.6s.
    idx=starts[:,None]+torch.arange(240,device=D)
    weight=(torch.sin((torch.arange(240,device=D)+.5)*math.pi/240)**2+.002)
    y=F.interpolate(z.transpose(1,2).float(),size=240,mode='linear',align_corners=False).transpose(1,2)
    a=torch.zeros(n,y.size(2),device=D);b=torch.zeros(n,device=D)
    a.index_add_(0,idx.flatten(),(y*weight[None,:,None]).flatten(0,1))
    b.index_add_(0,idx.flatten(),weight.expand(len(z),-1).flatten())
    y=a/b[:,None]
    return y
@torch.inference_mode()
def run():
    rows=groups()
    model=ev.restore()
    desc={}
    for k,kp,good in keypoints():
        data=np.load(P/f'hold_{k}.npz')
        x=torch.tensor(data['rgb'],device=D)
        pca=torch.tensor(np.load(P/f'pca_hold_{k}.npz')['rgb'],device=D)
        starts=torch.tensor(data['starts'],device=D)
        n=len(kp)
        ix=[i for i,r in enumerate(rows) if r['source']==k]
        peaks=torch.tensor([int(rows[i]['peak_f']) for i in ix],device=D)
        def add(name,z):
            y=descriptor(z,starts,n)
            times=(peaks[:,None,None]+torch.tensor([-18,0,18],device=D)[:,None]+torch.arange(-4,5,device=D)).clamp(0,n-1)
            event=y[times].mean(2)
            center=event[:,1]
            for label,v in [('static',center-y.mean(0)),('change',center-.5*(event[:,0]+event[:,2]))]:
                key=name+'_'+label
                if key not in desc:desc[key]=torch.empty(len(rows),v.size(1),device=D)
                desc[key][ix]=v
        h=x[:,:,:160].float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=model.token(model.transformer(model.local(h.transpose(1,2)).transpose(1,2)+model.pos))
        add('v2',z)
        add('grid',x[:,:,160:])
        add('pca',pca[:,:,160:])
        clips=kp[starts[:,None]+torch.arange(240,device=D)]
        add('rtmpose',load2('robust.pt')(inputs2(clips[...,:2],clips[...,2])))
        for f in ['rgb_synth','rgb_pseudo','rgb_sensor','pca_rgb_synth']+[f'fold{n}_'+p for n in range(3) for p in ['rgb_relative','pca_rgb_relative','pca_rgb_sensor','rgb_hybrid']]:
            for seed in [125,515,918]:
                net=load_rgb(f+'_'+str(seed))
                add(f+'_'+str(seed),net(pca if 'pca' in f else x))
    reports={k:compare(z,rows) for k,z in desc.items()}
    avg={}
    for k,v in reports.items():
        key=k.replace('_125_','_').replace('_515_','_').replace('_918_','_')
        if key.startswith('fold'):key='cv_'+key[6:]
        for act,s in v.items():avg.setdefault(key,{}).setdefault(act,[]).append(s['rank'])
    for k,m in avg.items():
        print(k,[(act,round(float(np.mean(vals)),3)) for act,vals in m.items() if act.startswith('arm')])
    (HERE/'retrieval.json').write_text(json.dumps(dict(mean={k:{a:float(np.mean(z)) for a,z in r.items()} for k,r in avg.items()},by_model=reports),indent=2))
if __name__=='__main__':run()
