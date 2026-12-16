"""Use the prior benchmark and the paired 52% fixed-sensor stress set."""
from recover_train import R,C,P,H,ortho,np,torch,json,SEEDS,sys
from evaluate import angle,yaw,wrap,diff
from refined_eval import paired
import csv
def write(name,rows):
    with (R/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def dataset(role):
    meta=[r for r in json.loads((R/'meta.json').read_text()) if r['role']==role]
    original=json.loads((R/'meta.json').read_text())
    base=np.concatenate([np.load(C/f'{s}.npy',mmap_mode='r')[:,:,:9] for s in ('full','crop','hard')])
    a=base[[r['role']==role for r in original]]
    t=np.load(P/'truth.npy')[[c['i'] for c in meta]]
    r=ortho(torch.from_numpy(a[:,:,3:9])).numpy()
    return meta,t,r,a[:,:,2]
def choice(m):
    dest={s:json.loads((R/f'{m}{s}.json').read_text())['score'] for s in SEEDS}
    return min(dest,key=dest.get),np.mean(list(dest.values()))
def scope(t,meta):
    kind=np.array([r['kind'] for r in meta]);full=kind=='full'
    lean=t[:,:,12]
    groups={k:np.broadcast_to((kind==k)[:,None],lean.shape) for k in ['full','crop','hard']}
    det=np.stack([np.load(P/r['folder']/f"{r['i']}.npz")['score']>.3 for r in meta])
    groups['hard_detected']=groups['hard']&det
    groups['hard_lost']=groups['hard']&~det
    groups['bend']=groups['full']&(lean>=30)&(lean<=110)
    groups['bend_hard']=groups['hard']&(lean>=30)&(lean<=110)
    groups['side']=groups['full']&(abs(yaw(t[:,:,3:12].reshape(-1,25,3,3))-0)>=60)&(abs(yaw(t[:,:,3:12].reshape(-1,25,3,3)))<=120)
    for k in ['full','crop','hard']:
        groups[k+'_big']=groups[k]&(np.ptp(t[:,:,2],axis=1)[:,None]>.35)
        groups[k+'_quiet']=groups[k]&(np.ptp(t[:,:,2],axis=1)[:,None]<.10)
    return groups
def evaluate(seeds):
    meta,t,r,z=dataset('test')
    ids=np.broadcast_to(np.array([c['id'] for c in meta])[:,None],z.shape)
    gt=t[:,:,3:12].reshape(-1,25,3,3).astype(float);tz=t[:,:,2].astype(float)
    g=scope(t,meta)
    _,vd,_,vp=dataset('dev');slope=float((vd[:,:,2]*vp).sum()/(vp**2).sum())
    print('dev fitted scale',slope)
    ref=np.stack([z]*len(seeds))
    depth={'E':ref,'scale':ref*slope}
    rot={'E':np.stack([r]*len(seeds))}
    for m in 'HIJK':
        a=np.stack([np.load(R/f'{m}{s}_test.npy') for s in seeds])
        assert np.isfinite(a).all()
        if m in 'HI':depth[m]=a
        else:rot[m]=a.reshape(len(seeds),-1,25,3,3)
    rows=[];byseed=[];ci=[]
    step=tz[:,4:]-tz[:,:-4]
    def avg(a,mask):
        return float(a[...,mask].mean()) if mask.any() else np.nan
    for m,p in depth.items():
        delta=p[:,:,4:]-p[:,:,:-4]
        for name,mask in g.items():
            good=mask[:,4:]&mask[:,:-4]
            move=good&(abs(step)>=.08);still=good&(abs(step)<.02)
            mae=abs(p-tz)*1000
            row=dict(model=m,group=name,n=int(mask.sum()),ref=avg(abs(tz)*1000,mask),mag=avg(abs(p)*1000,mask),
                     mae=avg(mae,mask),step=avg(1000*abs(delta-step),good),hits=avg((delta*np.sign(step)>=.04)*100.,move),
                     false_rate=avg((abs(delta)>=.04)*100.,still),moves=move.sum(),still=still.sum())
            rows.append(row)
            if name in ['full','crop','hard','bend','full_big','full_quiet']:
                print(m,name,np.round([row[k] for k in ['mag','mae','step','hits','false_rate']],2))
            if m in 'HI':
                for cmp in (['E','H'] if m=='I' else ['E']):
                    d=(mae.mean(0)-abs(depth[cmp]-tz).mean(0)*1000)[mask]
                    ci.append(dict(metric='depth',group=name,pair=m+cmp,**paired(d,ids[mask])))
                for j,s in enumerate(seeds):
                    byseed.append(dict(mode=m,seed=s,group=name,mae=avg(mae[j],mask),amp=avg(abs(p[j])*1000,mask)))
    write('depth.csv',rows)
    rows=[]
    for m,p in rot.items():
        yerr=abs(wrap(yaw(p)-yaw(gt)))
        e=angle(p,gt)
        speed=np.stack([angle(diff(a),diff(gt)) for a in p])
        for name,mask in g.items():
            good=mask[:,1:]&mask[:,:-1]
            row=dict(model=m,group=name,n=mask.sum(),rotation=avg(e,mask),yaw=avg(yerr,mask),
                     step=avg(speed,good),over90=avg(100.*(yerr>90),mask))
            rows.append(row)
            if name in ['full','crop','hard','hard_detected','bend','bend_hard']:
                print(m,name,np.round([row[k] for k in ['rotation','yaw','step','over90']],2))
            if m in 'JK':
                for cmp in (['E','J'] if m=='K' else ['E']):
                    d=(e.mean(0)-angle(rot[cmp],gt).mean(0))[mask]
                    ci.append(dict(metric='rot',group=name,pair=m+cmp,**paired(d,ids[mask])))
                for j,s in enumerate(seeds):
                    byseed.append(dict(mode=m,seed=s,group=name,mae=avg(e[j],mask),amp=''))
    write('orientation.csv',rows);write('paired.csv',ci);write('seed_metrics.csv',byseed)
    if len(seeds)>1:
        print('selection',{m:choice(m) for m in 'HIJK'})
        write('dev.csv',[dict(mode=m,chosen=choice(m)[0],mean_score=choice(m)[1]) for m in 'HIJK'])
if __name__=='__main__':evaluate([203] if 'first' in sys.argv else SEEDS)
