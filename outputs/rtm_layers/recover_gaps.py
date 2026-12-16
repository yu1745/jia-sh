"""Diagnostic only: offline interpolation during missed person detections."""
from recover_eval import dataset,angle,write,np,R,P,SEEDS
from scipy.spatial.transform import Rotation,Slerp
def gaps(role):
    meta,t,r,z=dataset(role)
    gt=t[:,:,3:12].reshape(-1,25,3,3)
    a=np.stack([np.load(P/m['folder']/f"{m['i']}.npz")['score']>.3 for m in meta])
    groups=np.full(a.shape,'found',dtype='U8')
    for k,b in enumerate(a):
        for i,j in np.flatnonzero(np.diff(np.r_[False,~b,False])).reshape(-1,2):
            groups[k,i:j]='none' if j-i==25 else 'edge' if i==0 or j==25 else 'short' if j-i<=4 else 'long'
    rows=[]
    for mode in 'EJK':
        before=[];after=[]
        for seed in SEEDS:
            p=r if mode=='E' else np.load(R/f'{mode}{seed}_{role}.npy').reshape(-1,25,3,3)
            q=p.copy()
            for k,b in enumerate(a):
                if b.all() or not b.any():continue
                ix=np.flatnonzero(b);pts=np.flatnonzero(~b)
                if len(ix)==1:q[k,pts]=p[k,ix[0]]
                else:q[k,pts]=Slerp(ix,Rotation.from_matrix(p[k,ix]))(pts.clip(ix[0],ix[-1])).as_matrix()
            before.append(angle(p,gt));after.append(angle(q,gt))
        for kind in ('crop','hard'):
            mask=np.broadcast_to(np.array([m['kind']==kind for m in meta])[:,None],a.shape)
            for name in ('all','found','short','long','edge','none'):
                flag=mask if name=='all' else mask&(groups==name)
                rows.append(dict(role=role,kind=kind,model=mode,group=name,n=int(flag.sum()),before=np.mean(np.stack(before)[:,flag]),after=np.mean(np.stack(after)[:,flag])))
    return rows
if __name__=='__main__':write('gaps.csv',gaps('dev')+gaps('test'))
