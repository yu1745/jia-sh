"""Motion-level resampling, validation selection and comparisons against the prior knee run."""
from large_train import *
from knee_train import restore,ortho
from knee_eval import depth
from evaluate import angle,yaw,wrap,diff
from refined_eval import paired
import csv
MODES=MODES+('Qlong','Qhard')

def save(name,rows):
    with (L/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def infer(bank,role):
    x,t,meta,idx=bank;ix=idx[role]
    def preds(models):
        return np.stack([predict(m,x,ix).cpu().numpy() for m in models])
    z={'small':preds(restore('S',s) for s in SEEDS)}
    o={'small':preds(restore('O',s) for s in SEEDS)}
    for m in MODES:
        (z if m in DEPTH else o)[m]=preds(read_weights(m,s) for s in SEEDS)
    return z,o,t[ix].cpu().numpy(),[meta[j] for j in ix.tolist()]

def angles(p):
    return ortho(torch.from_numpy(p[...,-6:])).numpy()
def orientation(p,t):
    gt=t[:,:,3:12].reshape(len(t),25,3,3)
    r=angles(p)
    yerr=abs(wrap(yaw(r)-yaw(gt)))
    return angle(r,gt),yerr,angle(r[:,:,1:]@r[:,:,:-1].swapaxes(-1,-2),diff(gt))
def rotstats(p,t,mask):
    e,ye,de=orientation(p,t)
    good=mask[:,1:]&mask[:,:-1]
    return dict(angle=e[:,mask].mean(),yaw=ye[:,mask].mean(),step=de[:,good].mean(),over90=(ye[:,mask]>90).mean()*100)
def run():
    bank=prior()
    z,o,t,r=infer(bank,'dev')
    dv=[dict(model=m,**depth(p,t)) for m,p in z.items()]
    rv=[dict(model=m,**rotstats(p,t,np.ones(t.shape[:2],bool))) for m,p in o.items()]
    save('dev_depth',dv);save('dev_orientation',rv)
    dz=min(dv,key=lambda row:row['loss'])['model'];ro=min(rv,key=lambda row:row['angle'])['model']
    seeds_d=np.argmin([depth(a[None],t)['loss'] for a in z[dz]])
    seeds_r=np.argmin(orientation(o[ro],t)[0].mean((1,2)))
    def uv(p,target):return np.abs(p[:,:,:,:2]-target[None,:,:,:2]).mean((1,2,3))*1000
    xy=min(('small','O'),key=lambda m:uv(o[m],t).mean())
    sel=dict(depth=dz,orientation=ro,xy=xy,dseed=SEEDS[seeds_d],rseed=SEEDS[seeds_r],xyseed=SEEDS[np.argmin(uv(o[xy],t))])
    (L/'selection.json').write_text(json.dumps(sel))
    print('chosen from dev',sel,flush=True)
    z,o,t,r=infer(bank,'test')
    ids=np.array([v['id'] for v in r]);full=np.array([v['bottom']==192 for v in r])
    deep=np.array([v['min_hip']<.55 for v in r]);bend=t[:,:,12]
    assert len(set(ids))==65 and full.sum()==231
    for group in [z,o]:
        key=dz if group is z else ro
        idx=seeds_d if group is z else seeds_r
        group['selected']=group[key][idx:idx+1]
        group['average']=group[key].mean(0,keepdims=True)
        group['small_avg']=group['small'].mean(0,keepdims=True)
    dr=[];rr=[];ci=[];ur=[]
    for group,mask in [('full',full),('all',np.ones(len(r),bool)),('crop',~full),('low55',deep),
                       ('big',full&(np.ptp(t[:,:,2],axis=1)>.35)),('quiet',full&(np.ptp(t[:,:,2],axis=1)<.1)),
                       ('bend',full&((bend>=30).sum(1)>=4))]:
        for m,p in z.items():dr.append(dict(model=m,group=group,n=int(mask.sum()),**depth(p[:,mask],t[mask])))
        for m in ['small','O']:
            e=abs(o[m][:,mask,:,:2]-t[None,mask,:,:2]).mean((0,1,2))*1000
            ur.append(dict(model=m,group=group,x=e[0],y=e[1]))
        for m in DEPTH:
            d=(abs(z[m][:,mask]-t[mask,:,2])-abs(z['small'][:,mask]-t[mask,:,2])).mean(0)*1000
            ci.append(dict(metric='mm',model=m,group=group,**paired(d.flatten(),np.repeat(ids[mask],25))))
    gy=abs(yaw(t[:,:,3:12].reshape(len(r),25,3,3)))
    f=np.broadcast_to(full[:,None],gy.shape)
    groups=dict(full=f,all=np.ones_like(f),crop=~f,side=f&(gy>=60)&(gy<=120),back=f&(gy>=135),
                front=f&(gy<45),bend=f&(bend>=30)&(bend<=110),both=f&(bend>=30)&(bend<=110)&(gy>=60)&(gy<=120),
                low55=np.broadcast_to(deep[:,None],f.shape))
    ref=orientation(o['small'],t)[0].mean(0)
    for group,mask in groups.items():
        for m,p in o.items():
            rr.append(dict(model=m,group=group,n=int(mask.sum()),**rotstats(p,t,mask)))
            if m in ['Q','R','J','O','Qlong','Qhard']:
                delta=(orientation(p,t)[0].mean(0)-ref)[mask]
                ci.append(dict(metric='degree',model=m,group=group,**paired(delta,np.broadcast_to(ids[:,None],mask.shape)[mask])))
    save('depth',dr);save('orientation',rr);save('paired',ci);save('xy',ur)
    for row in dr+rr:
        if row['group']=='full':print(row['model'],np.round(list(row.values())[3:],4))
if __name__=='__main__':run()
