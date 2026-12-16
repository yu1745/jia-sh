from run import *
from scipy.ndimage import gaussian_filter1d
import csv
data=dict(np.load(J/'audit/synthetic.npz'))
ids=list(data['ids'])
assert ids==[c['id'] for c in cfg]
probe=np.stack([np.load(J/f'probe/k6_space_map_{seed}.npz')['pred'][42:107,:,2] for seed in [203,517,941]])
def csvsave(name,rows):
    with open(A/name,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def delta(z):
    return np.diff(z.reshape(*z.shape[:-1],16,15)[...,:6].mean(-1),axis=-1)
def patch(d,xy,r):
    x,y=np.rint(xy).astype(int).T
    return np.array([np.median(t[max(0,v-r):v+r+1,max(0,u-r):u+r+1]) for t,u,v in zip(d,np.clip(x,0,209),np.clip(y,0,377))])
def sample(i):
    out=W/f'{i}_measure_v2.npz'
    if out.exists():return dict(np.load(out))
    real=i in clips
    pose=np.load(W/f'{i}_pose.npy')
    dep=np.load(W/f'{i}_depth.npy',mmap_mode='r')
    h=384 if real else 192
    xy=pose[:,:,:2]*[210/(h*9/16),378/h]
    hip=xy[:,11:13].mean(1)
    torso=xy[:,5:7].mean(1)
    if real:
        fov=50.
        v=-np.load(J/f'audit/{i}_k6_space_0.npz')['data'][clips[i]*30:clips[i]*30+240,2]
        gt=np.full(240,np.nan);v=v-v[0]
    else:
        j=ids.index(i);c=cfg[j]
        fov=c['fov'];v=-data['k6_space0'][j,:,2]
        gt=-data['truth'][j,:,2]
    fy=378/(2*np.tan(np.deg2rad(fov/2)));fx=fy*210/(378*9/16)
    factor=(fx+fy)/600
    hip_d=patch(dep,hip,3)*factor
    mid_d=patch(dep,hip*.6+torso*.4,3)*factor
    # Fixed upper curtain, excluding central band. Exclude pixels varying with the person.
    frames=rgb(i)
    sampled=np.stack([cv2.resize(t,(210,378),interpolation=cv2.INTER_LINEAR)[::4,::4] for t in frames])
    y,x=np.mgrid[:378:4,:210:4]
    keep=(y>16)&(y<290)&((x<35)|(x>175))
    std=sampled.astype('f').std(axis=0).max(-1)
    keep&=std<=np.percentile(std[keep],50)
    bg=np.median(dep[:,::4,::4][:,keep],axis=1)*factor
    corrected=hip_d*np.median(bg)/bg
    res=dict(fov=fov,fy=fy,fx=fx,hip=hip,conf=pose[:,11:13,2].min(1),Z=hip_d,B=bg,
             gt=gt,v=v,raw=hip_d[0]-hip_d,bg=corrected[0]-corrected,mid=mid_d[0]-mid_d,
             diff=(hip_d[0]-bg[0])-(hip_d-bg),count=keep.sum())
    if not real:
        a=np.fromfile(f'work/sixh/motion/{i}.raw','f',count=240*87,offset=c['start']*348).reshape(240,87)
        co,si=np.cos(c['theta']),np.sin(c['theta'])
        X,Y,Z=((a[:,10:13]*.105-c['delta'])@np.array([[co,0,-si],[0,1,0],[si,0,co]])).T
        Z=Z+c['distance']
        assert np.allclose(Z[0]-Z,gt,atol=1e-5)
        # Rocketbox 01/07/08 use the same rest-pose pelvis offset in the GLB hierarchy.
        with open(f"work/rocket/{c['wear']}.glb",'rb') as file:
            header=file.read(20)
            nodes=json.loads(file.read(int.from_bytes(header[12:16],'little')))['nodes']
        bone=next(j for j,n in enumerate(nodes) if n.get('name')=='Bip01 Pelvis')
        root=next(n for n in nodes if bone in n.get('children',[]))
        assert root['name']=='Bip01' and np.linalg.norm(nodes[bone]['translation'])<1e-4
        Y+=root['translation'][1]
        uv=np.c_[104.5+fx*(X-c['offset'])/Z,188.5-fy*(Y-c['height'])/Z]
        oracle=patch(dep,uv,3)*factor
        res.update(uv=uv,oracle=oracle[0]-oracle,dist=Z)
    res.update(low=gaussian_filter1d(res['bg'],3))
    res['low']-=res['low'][0]
    assert all(np.isfinite(v).all() for k,v in res.items() if k!='gt')
    np.savez(out,**res)
    return res
def rates(g,p):
    x,y=delta(g),delta(p)
    mv=abs(x)>=.08;quiet=abs(x)<=.02
    ok=(x*y>0);hit=(abs(y)>=.08)
    e=np.abs(p-g).mean(-1)*1000;s=np.ptp(g,axis=-1)<.30
    return dict(mae=e.mean(),step=np.mean(abs(x-y))*1000,direction=ok[mv].mean()*100,hit=(ok&hit)[mv].mean()*100,
        reverse=(~ok&hit)[mv].mean()*100,fp=hit[quiet].mean()*100,small=e[s].mean() if s.any() else None,
        big=e[~s].mean() if (~s).any() else None,ratio=np.median(abs(y[mv]/x[mv])),moving=mv.sum(),still=quiet.sum(),noise=np.median(abs(np.diff(p,axis=-1)))*1000)
def report():
    rows=[];real=[];allz={};scores=[]
    for i in keys:
        if not (W/f'{i}_depth.npy').exists() or not (W/f'{i}_pose.npy').exists():continue
        d=sample(i);allz[i]=d
        if i in clips:
            for k in ['v','raw','bg','low']:
                p=d[k]
                real.append(dict(id=i,model=k,range_m=np.ptp(p),step_m=np.abs(delta(p)).mean(),frame_change_mm=np.median(abs(np.diff(p)))*1000,
                        above8=(abs(delta(p))>=.08).sum(),bg_swing=np.ptp(d['B']),hip_bg_r=np.corrcoef(d['Z'],d['B'])[0,1]))
        else:
            rows.append(dict(id=i,fov=d['fov'],fy=d['fy'],fx=d['fx'],hip_err_px=np.median(np.linalg.norm(d['hip']-d['uv'],axis=1)),
                hip_score=np.median(d['conf']),bg_pixels=d['count'],gt_range_m=np.ptp(d['gt']),median_true_m=np.median(d['dist']),median_est_m=np.median(d['Z']),
                **{k+'_mm':abs(d[k]-d['gt']).mean()*1000 for k in ['v','raw','bg','mid','oracle','low']}))
    print('Processed',len(rows))
    if real:csvsave('real.csv',real)
    if not rows:return
    csvsave('clips.csv',rows)
    subset=[i for i in ids if i in allz]
    z={key:np.stack([allz[i][key] for i in subset]) for key in ['gt','v','raw','bg','mid','oracle','low','diff']}
    z['zero']=np.zeros_like(z['v'])
    g=z.pop('gt')
    # No training and no tuning per clip. Small fixed contribution as a diagnostic only.
    z['mix90']=.9*z['v']+.1*z['low']
    z['mix50']=.5*z['v']+.5*z['low']
    z['shrink90']=.9*z['v']
    z['shrink50']=.5*z['v']
    for k,p in z.items():
        scores.append(dict(model=k,**rates(g,p)))
    ps=probe[:,[ids.index(i) for i in subset]]
    for k,p in [('probe',ps),('probe90',.9*ps+.1*z['low']),('pShrink90',.9*ps)]:
        each=[rates(g,v) for v in p]
        scores.append(dict(model=k,**{f:np.mean([s[f] for s in each]) for f in each[0]}))
    csvsave('summary.csv',scores)
    for r in scores:print(r['model'],[round(float(r[k]),2) for k in ['mae','step','direction','hit','reverse','fp','small','big','ratio']])
    if len(rows)!=65:return
    np.savez_compressed(A/'trajectories.npz',ids=ids,truth=g,probe=ps,**z)
    ri=np.random.default_rng(42).integers(65,size=(10000,65));intervals=[]
    for m in ['raw','bg','low','mix90','mix50','shrink90','shrink50','mix90_vs_shrink90']:
        for metric,func in [('depth',lambda x:abs(g-x).mean(1)),('step',lambda x:abs(delta(g)-delta(x)).mean(1))]:
            left,right=m.split('_vs_') if '_vs_' in m else (m,'v')
            ds=(func(z[left])-func(z[right]))*1000
            lo,hi=np.percentile(ds[ri].mean(1),[2.5,97.5])
            intervals.append(dict(name=m,metric=metric,vs_v_mm=ds.mean(),lo=lo,hi=hi))
    csvsave('intervals.csv',intervals)
if __name__=='__main__':report()
