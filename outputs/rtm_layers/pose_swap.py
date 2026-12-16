"""Frozen pipeline intervention. Keep RTM confidence, visual features, boxes and all downstream weights."""
from pose_eval import *
from hard_eval import restore
from large_train import read_weights
from recover_cache import model,project,coords
@torch.inference_mode()
def run():
    ix=np.array([i for i,c in enumerate(jobs) if c['role']=='test'])
    ids=np.array([jobs[i]['id'] for i in ix]);gt=np.load(P/'truth.npy')[ix,:,:12]
    targets=torch.as_tensor(gt,device='cuda')
    ref=np.load(B/'rtm.npz');zref=ref['z'][ix];box=ref['box'][ix];score=ref['score'][ix]
    grids=[]
    for i in ix:
        with np.load(P/f'full/{i}.npz') as f:grids.append(f['D'])
    grids=torch.as_tensor(np.stack(grids),device='cuda')
    encoder=model('E',203)
    s=read_weights('cont',517);q=restore('hard',941);o=read_weights('O',203)
    rows=[];ci=[]
    for m in MODELS:
        if m!='rtm' and not (B/f'{m}.npy').exists():continue
        z=zref.copy()
        if m!='rtm':z[:,:,:,:2]=np.load(B/f'{m}.npy')[ix,:,:,:2]
        geom=[coords(z[k],box[k],score[k],jobs[i]['fov']) for k,i in enumerate(ix)]
        x,sc=[torch.as_tensor(np.stack(a),device='cuda') for a in zip(*geom)]
        zz=torch.as_tensor(z,device='cuda')
        res=[]
        for j in range(0,len(ix),20):
            sl=slice(j,j+20)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a=project(encoder,x[sl],zz[sl],grids[sl],sc[sl])
                res.append(torch.cat([o(a)[:,:,:2],s(a)[:,:,None],q(a)],dim=2))
        pred=torch.cat(res)
        v=metrics(pred,targets)
        r=ortho(pred[:,:,3:]).cpu().numpy();truth=gt[:,:,3:12].reshape(len(gt),25,3,3)
        rows.append(dict(model=m,**v,yaw=abs(wrap(yaw(r)-yaw(truth))).mean(),score=v['angle_loss']+.6*v['depth_loss']))
        e=dict(angle=angle(r,truth),mm=abs(pred[:,:,2].cpu().numpy()-gt[:,:,2])*1000)
        if m=='rtm':base=e
        else:
            for k,err in e.items():ci.append(dict(model=m,metric=k,**paired((err-base[k]).flatten(),np.repeat(ids,25))))
        print(m,np.round([rows[-1][k] for k in ('angle_loss','depth_loss','angle','mm','yaw')],4),flush=True)
    save('swap',rows);save('swap_paired',ci)
if __name__=='__main__':run()
