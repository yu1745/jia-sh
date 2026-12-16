"""Learned descriptors rank real clips. A view is never counted as a new motion."""
from discover import *
from pose_data import recipe,poses,camera,setting,checks,STYLES
from concurrent.futures import ProcessPoolExecutor

@torch.inference_mode()
def embed(rows,net=None):
    if net is None:net=load_teacher()
    codes=[]
    norm=np.load(LOG/'norm.npz')
    for start in range(0,len(rows),128):
        xs=[describe(raw(c['id'])[c['start']:c['start']+240]) for c in rows[start:start+128]]
        y=net(torch.from_numpy(np.stack(xs))).numpy()
        codes.append(((y-norm['mean'])/norm['sd']).clip(-4,4))
    return np.concatenate(codes)

def descriptors(z):
    # Multiple time resolutions. No segmentation or class assignments.
    a=torch.from_numpy(z)
    f=torch.cat([a.mean(2),a.std(2),a.diff(dim=2).abs().mean(2),
                 a.reshape(len(z),4,4,15,8).mean(3).flatten(2)],2)
    return F.normalize(f,dim=2).flatten(1)*.5

def rank(rows):
    torch.set_num_threads(4)
    refs=list({(c['id'],c['start']):c for c in recipes}.values())
    assert len(refs)==1342+107
    z=embed(refs+rows)
    x=descriptors(z)
    # Closest temporal matches are checked on all four continuous streams.
    # Held-out rows serve only as an exclusion fingerprint. They never set ranks.
    first=len(refs)
    train_ref=[i for i,c in enumerate(refs) if c['id'] not in held]
    base=x[train_ref]; new=x[first:]
    scores=[];skip={};retrieval=[]
    for a in range(0,len(rows),256):
        query=new[a:a+256]
        sim=query@x.T
        best,idx=sim.topk(12,1)
        for t,ix in enumerate(idx.numpy()):
            pos=a+t
            for b in ix:
                if b>=first+pos or b in skip:continue
                if sim[t,b]<.92:break
                if np.mean((z[first+pos]-z[b])**2)<.075:
                    skip[first+pos]=int(b);break
        novelty=1-(query@base.T).max(1).values
        density=(query@new.T).topk(10,1).values[:,1:].mean(1)
        scores.extend((novelty*.65+(1-density)*.35).numpy().tolist())
    rng=np.random.default_rng(1303)
    motion=np.mean(abs(np.diff(z[first:],axis=2)),axis=(1,2,3))
    keep=[j for j in range(len(rows)) if first+j not in skip and motion[j]>.018]
    # Weighted order without replacement. Bound any preference for outliers.
    priority=np.clip(.5+np.array(scores)*2,.5,1.7)
    key=-np.log(rng.uniform(size=len(rows)))/priority
    order=sorted(keep,key=key.__getitem__)
    selected=order[:TARGET-1342]
    for i in selected[:12]:
        sim=new@new[i]
        sim[[j for j,c in enumerate(rows) if c['id']==rows[i]['id']]]=-1
        b=int(sim.argmax())
        retrieval.append(dict(query=[rows[i]['id'],rows[i]['start']],nearest=[rows[b]['id'],rows[b]['start']],cosine=float(sim[b])))
    dump(LOG/'ranking.json',dict(total=len(rows),duplicate=len(skip),low_motion=len(rows)-len(keep)-len(skip),
              selected=len(selected),examples=retrieval,rank_mean=float(np.mean(np.array(scores)[selected]))))
    return [dict(rows[j],novelty=round(float(scores[j]),6)) for j in selected]

def augment(pair):
    c,index=pair
    k,start=c['id'],c['start']
    rng=np.random.default_rng([55631,index])
    roster=[w for w in ROSTER if w!=c['wear']]
    if index%5==0:roster=[w for w in ('11','15') if w!=c['wear']]
    for trial in range(3):
        v=recipe(k,start,10+trial,str(rng.choice(roster)))
        v['room']=str(rng.choice([s for s in STYLES if s!=c['room']]))
        v['black']=bool(index%5==0 or rng.random()<.30)
        v['variant']=10+trial
        j,sl,q=poses(v)
        if q[0]>.25 or q[1]>.11 or q[2]>.75:continue
        z=j[sl]
        angles=[np.pi,np.pi/2,-np.pi/2]
        for r in range(3):
            ang=c['theta']+angles[(index+r)%3]+rng.uniform(-.10,.10)
            if camera(v,z,ang) and not checks(z,v)['flags']:
                # Fixed bottom-of-frame truncation, no occluding rectangles.
                # Preserve knees in every frame. Leave low stances full-body.
                if index%4==1:
                    co,si=np.cos(ang),np.sin(ang)
                    depth=v['distance']-z[:,:,0]*si-z[:,:,2]*co
                    y=192-(z[:,:,1]-v['height'])*192/np.tan(np.radians(v['fov'])/2)/depth
                    cutoff=int(np.ceil(y[:,13:15].max()+10))
                    if cutoff<335 and z[:,11:13,1].mean(1).min()>.70:
                        v['bottom']=int(rng.integers(max(cutoff,279),353))
                return v
    return None

def main():
    rows=json.loads((LOG/'screened.json').read_text())
    unique=rank(rows)
    print('Independent',len(unique)+1342,flush=True)
    rng=np.random.default_rng(782)
    plan=[];schedule=[];seen=0
    with ProcessPoolExecutor(4) as pool:
        for size in (2,5,10):
            stop=min(len(unique),(size-1)*1342)
            if stop<=seen:break
            block=unique[seen:stop]
            need=round(stop*385/1342)-round(seen*385/1342)
            # Add views to a subset at the same ratio as the old training set.
            picks=rng.permutation(len(block))[:need+30]
            views=list(pool.map(augment,[(block[q],int(q+seen)) for q in picks],chunksize=12))
            views=[v for v in views if v is not None][:need]
            plan.extend(block+views)
            seen=stop
            schedule.append(dict(name=f'w{seen+1342}',independent=seen+1342,count=len(plan),
                                 multiple=round((seen+1342)/1342,4),extra_views=len(plan)-seen))
            print(schedule[-1],flush=True)
    sources={x['id'] for x in json.loads((LOG/'sources.json').read_text())}|allowed
    assert {c['id'] for c in plan}<=sources and not held.intersection(c['id'] for c in plan)
    assert len({(c['id'],c['start']) for c in plan})==seen
    dump(LOG/'plan.json',plan)
    dump(LOG/'schedule.json',schedule)
if __name__=='__main__':main()
