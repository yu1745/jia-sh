"""Select with dev only, then evaluate on the motion-disjoint test partition."""
from knee_train import *
from refined_eval import paired
import csv
D='HMAVLRST'
def save(file,rows):
    with (A/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def depth(p,t):
    e=p-t[None,:,:,2]
    dz=t[:,4:,2]-t[:,:-4,2]
    d=p[:,:,4:]-p[:,:,:-4]
    mask=abs(dz)>=.08;quiet=abs(dz)<.02
    val=(abs(e).mean()+.65*abs(np.diff(e,axis=2)).mean()+.55*abs(e[:,:,4:]-e[:,:,:-4]).mean())*5
    return dict(loss=round(float(val),6),mm=abs(e).mean()*1000,delta=abs(d-dz).mean()*1000,
                hit=(d[:,mask]*np.sign(dz[mask])>=.04).mean()*100,false=(abs(d[:,quiet])>=.04).mean()*100,
                amp=abs(p).mean()*1000,truth=abs(t[:,:,2]).mean()*1000)
def other(p,t):
    e=abs(p[:,:,:,:2]-t[None,:,:,:2])*1000
    rot=ortho(torch.from_numpy(p[:,:,:,2:])).flatten(-2).numpy()
    r=np.rad2deg(np.arccos((((rot*t[None,:,:,3:12]).sum(-1)-1)/2).clip(-1,1)))
    def yaw(q):return np.rad2deg(np.arctan2(q[...,2],q[...,8]))
    dy=abs((yaw(rot)-yaw(t[:,:,3:12])+180)%360-180)
    return dict(rotation=r.mean(),yaw=dy.mean(),x=e[...,0].mean(),y=e[...,1].mean())
def infer(bank,role):
    x,t,meta,ids=bank;ix=ids[role]
    base=x[ix];base_o=torch.cat([base[:,:,:2],base[:,:,3:9]],2)
    z={'E':base[None,:,:,2].cpu().numpy()}
    o={'E':base_o[None].cpu().numpy()}
    def batch(m,folder=A):
        return torch.stack([predict(restore(m,s,folder),x,ix) for s in SEEDS]).cpu().numpy()
    z['previous']=batch('H',R)
    o['previous']=np.concatenate([np.repeat(o['E'][:,:,:,:2],3,0),batch('K',R)],axis=-1)
    for m in D:z[m]=batch(m)
    o['O']=batch('O')
    return z,o,t[ix].cpu().numpy(),[meta[j] for j in ix.tolist()]

def run():
    bank=load();z,o,t,r=infer(bank,'dev')
    rows=[dict(model=m,**depth(p,t)) for m,p in z.items()]
    save('dev.csv',rows)
    chosen=min(D,key=lambda m:depth(z[m],t)['loss'])
    seedidx=int(np.argmin([depth(p[None],t)['loss'] for p in z[chosen]]))
    # E or O for lateral/vertical. Compare both with K for rotation.
    ori=[dict(model=m,**other(p,t)) for m,p in o.items()]
    save('dev_pose.csv',ori)
    rot=min(ori,key=lambda r:r['rotation'])['model']
    xy=min(['E','O'],key=lambda m:other(o[m],t)['x']+other(o[m],t)['y'])
    summary=dict(mode=chosen,seed=SEEDS[seedidx],xy=xy,rotation=rot)
    print(summary,flush=True)
    (A/'selection.json').write_text(json.dumps(summary))
    z,o,t,r=infer(bank,'test')
    ids=np.array([v['id'] for v in r]);full=np.array([v['bottom']==192 for v in r])
    low=np.array([v['low'] for v in r])
    deep=np.array([v['min_hip']<.55 for v in r])
    ix=np.array([i['i'] for i in r])
    assert len(set(ids))==65
    bend=(t[:,:,12]>=30).sum(1)>=4
    masks=dict(all=np.ones(len(r),bool),full=full,paired_full=full&np.isin(ix,ix[~full]),crop=~full,low=low,deep=deep,bend=full&bend,
               big=full&(np.ptp(t[:,:,2],axis=1)>.35),quiet=full&(np.ptp(t[:,:,2],axis=1)<.1))
    z['selected']=z[chosen][seedidx:seedidx+1]
    z['average']=z[chosen].mean(0,keepdims=True)
    z['previous_single']=z['previous'][2:]
    z['previous_avg']=z['previous'].mean(0,keepdims=True)
    z['H_avg']=z['H'].mean(0,keepdims=True)
    o['O_avg']=o['O'].mean(0,keepdims=True)
    rows=[];poses=[];confidence=[]
    for group,mask in masks.items():
        fields=dict(group=group,n=int(mask.sum()),dances=len(set(ids[mask])))
        for m,p in z.items():
            rows.append(dict(model=m,**fields,**depth(p[:,mask],t[mask])))
        for m,p in o.items():poses.append(dict(model=m,**fields,**other(p[:,mask],t[mask])))
        def errors(m):return abs(z[m][:,mask]-t[mask,:,2]).mean(0)*1000
        for a,b in [(chosen,'H'),(chosen,'previous'),('average','previous_avg'),('average','H_avg'),('selected','previous_single')]:
            confidence.append(dict(model=a,ref=b,group=group,**paired((errors(a)-errors(b)).reshape(-1),np.repeat(ids[mask],25))))
    save('test.csv',rows);save('test_pose.csv',poses);save('paired.csv',confidence)
    for row in rows:
        if row['group'] in ('full','crop','deep','all') and row['model'] in ('previous','H',chosen,'average'):
            print(row['group'],row['model'],np.round([row[k] for k in ('loss','mm','delta','hit','false')],3))
if __name__=='__main__':run()
