"""Only admit windows containing back-facing ground truth. All test masks are computed before scoring."""
from hard_eval import restore as previous
from knee_data import H
from knee_train import P,SEEDS,load as prior,predict,torch,np,ortho,json
from collections import Counter
L=H/'rear';B=P/'rear'
def mask(t):
    return abs(np.arctan2(t[:,:,5],t[:,:,11]))>=np.deg2rad(135)

def data(role):
    chunks=[];labels=[];metadata=[];masks=[];valids=[];sources=Counter()
    def ingest(x,t,meta,valid=None):
        if not len(t):return
        valid=np.ones(t.shape[:2],bool) if valid is None else valid
        back=mask(t)&valid
        flag=back.any(1)
        if not flag.any():return
        chunks.append(x[flag]);labels.append(t[flag,:,:12]);masks.append(back[flag]);valids.append(valid[flag])
        metadata.extend(r for r,keep in zip(meta,flag) if keep)
    x,t,m,ids=prior();ix=ids[role]
    old=ix.tolist()
    ingest(x[ix].cpu().numpy(),t[ix].cpu().numpy(),[dict(group='original' if m[i]['bottom']==192 else 'crop',id=m[i]['id'],i=i) for i in old])
    del x,t
    if role=='train':
        plan=json.loads((H/'large/plan.json').read_text())
        y=np.load(P/'large/truth.npy')
        for lo in range(0,len(plan),200):
            with np.load(P/f'large/b{lo}.npz') as f:
                for key,ii in [('x',list(range(lo,min(lo+200,len(plan))))),('crop',f['idx'].tolist())]:
                    ingest(f[key],y[ii],[dict(group='large_'+key,id=plan[i]['id'],i=i) for i in ii])
    for name in ['hard','rear']:
        plan=json.loads((H/name/'plan.json').read_text())
        y=np.load(P/name/'labels.npy')
        valid=np.load(B/'valid.npy') if name=='rear' else np.ones(y.shape[:2],bool)
        for lo in range(0,len(plan),200):
            with np.load(P/name/f'f{lo}.npz') as f:
                ii=f['ids'];take=np.array([plan[i]['role']==role for i in ii])
                if name=='rear':
                    assert len(ii)==min(len(plan)-lo,200)
                    assert (mask(y[ii])&valid[ii]).any(1).all()
                if not take.any():continue
                meta=[dict(group='hard' if name=='hard' else plan[i]['kind'],id=plan[i]['id'],i=int(i)) for i in ii[take]]
                ingest(f['x'][take],y[ii[take]],meta,valid[ii[take]])
    vv=np.concatenate(valids);mm=np.concatenate(masks);y=np.concatenate(labels)
    assert np.array_equal(mask(y)&vv,mm)
    gr=np.array([r['group'] for r in metadata]);dances=np.array([r['id'] for r in metadata])
    inventory={}
    for g in np.unique(gr):
        take=gr==g
        inventory[str(g)]=dict(windows=int(take.sum()),frames=int(mm[take].sum()),dances=len(set(dances[take])),one_frame=int((mm[take].sum(1)==1).sum()))
    if role!='train':
        expected=json.loads((L/'coverage.json').read_text())['samples']
        assert inventory['natural']['frames']==expected[role]
        assert inventory.get('brief',{}).get('frames',0)==expected.get(role+'_brief',0)
    print(role,len(y),int(mm.sum()),inventory,flush=True)
    (L/(role+'_counts.json')).write_text(json.dumps(inventory,indent=2))
    (L/(role+'_included.json')).write_text(json.dumps([dict(c,frames=np.flatnonzero(z).tolist()) for c,z in zip(metadata,mm)]))
    return torch.from_numpy(np.concatenate(chunks)).cuda(),torch.from_numpy(y).cuda(),torch.from_numpy(mm).cuda(),gr,dances,vv
def weights(m,g):
    # Equal weight to the two legacy collections, native camera and generated rear-camera views.
    arr=np.where(g=='brief','natural',np.where(g=='crop','original',g))
    w=torch.zeros_like(m,dtype=torch.float32)
    for k in np.unique(arr):
        rows=torch.as_tensor(arr==k,device='cuda')
        w[rows]=m[rows].float()/m[rows].sum()
    return w/w.sum()
if __name__=='__main__':data('dev')
