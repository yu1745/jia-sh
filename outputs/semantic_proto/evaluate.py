"""Evaluate strictly disjoint motions. Do not select weights here."""
from inference import *
import csv
def mae(p,y):
    err=abs(p-y)
    err[...,5]=abs((p[...,5]-y[...,5]+180)%360-180)
    return err
def div(n,d):return float(n/d) if d else None
def measures(q,y):
    lab=y[:,:,:13]
    v=y[:,:,15:]
    pred=axes(decode(torch.tensor(q),torch.tensor(mix)).numpy())
    noarm=q.copy()
    noarm[:,:,11:13]=0
    blank=axes(decode(torch.tensor(noarm),torch.tensor(mix)).numpy())
    err=mae(pred,v)
    simple=mae(np.zeros_like(v),v)
    same=np.sign(lab)==np.sign(q[:,:,:13])
    g=abs(lab)>=.35
    f=abs(q[:,:,:13])>=.35
    rules={}
    for i,k in enumerate(cfg['rules']):
        hit=(g[:,:,i]&f[:,:,i]&same[:,:,i]).sum()
        ng=int(g[:,:,i].sum());nf=int(f[:,:,i].sum())
        quiet=abs(lab[:,:,i])<.10
        rules[k]=dict(active=ng,pred=nf,correct=int(hit),precision=div(hit,nf),recall=div(hit,ng),
            f1=div(2*hit,ng+nf),false_quiet=div((f[:,:,i]&quiet).sum(),quiet.sum()),
            quiet=int(quiet.sum()),corr=float(np.corrcoef(lab[:,:,i].ravel(),q[:,:,i].ravel())[0,1]))
    arm=g[:,:,11:13].any(2)
    calm=arm&(abs(lab[:,:,:11]).max(2)<.20)
    sub={}
    for k,mask in [('arm',arm),('quiet_trunk',calm)]:
        sub[k]=dict(frames=int(mask.sum()),clips=int(mask.any(1).sum()),
            with_arms=err[mask].mean(0).tolist(),without_arms=mae(blank,v)[mask].mean(0).tolist(),
            recall=div((same[:,:,11:13]&f[:,:,11:13]&g[:,:,11:13])[mask].sum(),g[:,:,11:13][mask].sum()))
    return dict(frames=int(v[:,:,0].size),mae=err.mean((0,1)).tolist(),idle_mae=simple.mean((0,1)).tolist(),
        corr=[float(np.corrcoef(v[:,:,i].ravel(),pred[:,:,i].ravel())[0,1]) for i in range(5)],
        yaw_over90=float((err[:,:,5]>90).mean()),rules=rules,sub=sub)
@torch.inference_mode()
def run():
    data=np.load(P/'labels.npz')
    net=restore()
    raw=read(data['idx'][D:])
    q=actions(torch.cat([net(z.cuda())[0] for z in raw.split(8)])).cpu().numpy()
    y=data['labels'][D:]
    gt=y[:,:,15:]
    assert mae(axes(decode(torch.from_numpy(y[:,:,:15]),net.mix.cpu()).numpy()),gt).max()<.002
    pred=axes(decode(torch.tensor(q),net.mix.cpu()).numpy())
    np.savez(HERE/'prediction.npz',gt=gt,pred=pred,q=q,labels=y[:,:,:13],ids=data['ids'][D:])
    out={}
    for k,a,b in [('seen',0,65),('02',65,130),('04',130,195),('new',65,195),('all',0,195)]:
        result=measures(q[a:b],y[a:b]);out[k]=result
        print(k,np.round(result['mae'],4),'corr',np.round(result['corr'],3),'yaw_over90',round(result['yaw_over90'],4))
    print('arms',out['seen']['sub'])
    print('idle',out['all']['idle_mae'])
    for k,r in out['all']['rules'].items():print(k,r['active'],r['pred'],r['correct'],r['f1'],r['corr'])
    out['selection']=min(json.loads((HERE/'history.json').read_text()),key=lambda r:r['dev'][-1])
    (HERE/'metrics.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':run()
