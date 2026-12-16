"""Audit large yaw errors on the original back-view subset. No tuning."""
from hard_eval import prior,restore,SEEDS,angle,yaw,wrap,ortho,predict,save,np,torch
def audit():
    x,t,meta,idx=prior()
    ix=idx['test'];ids=np.array([meta[i]['id'] for i in ix.tolist()])
    full=np.array([meta[i]['bottom']==192 for i in ix.tolist()])[:,None]
    r=t[ix,:,3:12].cpu().numpy().reshape(len(ix),25,3,3)
    back=(abs(yaw(r))>=135)&full
    rows=[]
    for mode in ('prior','hard'):
        rot=ortho(torch.stack([predict(restore(mode,s),x,ix) for s in SEEDS])).cpu().numpy()
        err=angle(rot,r)
        bad=abs(wrap(yaw(rot)-yaw(r)))>90
        for k in np.unique(ids[back.any(1)]):
            group=back&(ids[:,None]==k)
            rows.append(dict(mode=mode,id=int(k),frames=int(group.sum()),bad=int(bad[:,group].sum()),angle=err[:,group].mean()))
        print(mode,back.sum(),int(bad[:,back].sum()),int((err[:,back]>90).sum()),sorted([(q['bad'],q['id']) for q in rows if q['mode']==mode],reverse=True)[:6])
    save('back',rows)
if __name__=='__main__':audit()
