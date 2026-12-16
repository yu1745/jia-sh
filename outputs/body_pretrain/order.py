from report import *
W=H.parents[1]/'work'
jobs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())
def labels(c):
    k=c['id'];a=c['theta'];co,si=np.cos(a),np.sin(a)
    M=np.array([[co,0,si],[0,1,0],[-si,0,co]])
    return np.fromfile(W/f'motion/{k}.bin','f').reshape(-1,17,3)[c['start']:c['start']+100]@M.T
def order(j):
    def dx(k):return j[...,k,0]-j[...,k+1,0]
    return (dx(11)*dx(15)<0)
if __name__=='__main__':
    y=np.stack([labels(c) for c in jobs])
    k=np.array([c['id'] for c in jobs])
    print('training reversed',order(y[48:]).mean())
    for i in np.unique(k):
        a=y[k==i]
        print(i,round(order(a).mean(),3))
    rows=[]
    for tag in METHODS:
        for seed in SEEDS:
            if not source(tag,seed).exists():continue
            p,b=load(tag,seed)
            assert np.array_equal(order(b),order(y[16:48]))
            err=norm(p[...,15:17,:]-b[...,15:17,:]).mean(-1)*1000
            flip=order(b)
            for i in [12,15]:
                mask=k[16:48]==i
                a=mask[:,None]&flip
                h=mask[:,None]&~flip
                rows.append([tag,seed,i,flip[mask].mean(),order(p[:,mask]).mean(),err[:,a].mean(),err[:,h].mean(),err[:,mask].mean()])
    save('leg_order','method seed vmd opposite_gt opposite_pred opposite_mm same_mm all_feet_mm',rows)
