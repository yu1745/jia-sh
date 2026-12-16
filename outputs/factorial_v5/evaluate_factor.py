"""One evaluation for four models. Shared frozen readouts are trained only on training IDs."""
from fit import *
from pathlib import Path
from train_main import decode,mix
sys.path.insert(0,str(O/'semantic_v5'))
from evaluate import report
from network import axes
import hashlib
tgt=np.load(P/'targets.npz')
truth=tgt['truth']
physical=tgt['physical']
test=slice(D,L)
tags=['vj_geo','vj_sem','rx_geo','rx_sem']
def wrap(x):return (x+180)%360-180
def toaxes(v):
    v=np.asarray(v,dtype='f')
    a=axes(v)
    a[:,:,:5]=a[:,:,:5].clip(-np.array([1.,1.,1.,48.,85.]),np.array([1.,1.,1.,48.,85.]))
    return a
def fit_ridge(z,t,Train):
    # Four frame targets per token. Same fixed strength in all cells.
    X=z[Train].reshape(-1,96).astype('d')
    mu=X.mean(0);sd=X.std(0).clip(.01)
    X=(X-mu)/sd
    Y=t[Train].reshape(len(X),-1).astype('d')
    bias=Y.mean(0)
    B=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.01*len(X),X.T@(Y-bias))
    return (((z[test]-mu)/sd)@B+bias).reshape(L-D,240,-1).astype('f')
def score_pose(v):
    p=physical[test]
    angles=lambda h:np.degrees(np.arctan2(h[:,:,5],h[:,:,6]))
    return dict(pos_mm=(abs(p[:,:,:3]-v[:,:,:3]).mean((0,1))*1000).tolist(),
        lean_bend=np.degrees(abs(v[:,:,3:5]-p[:,:,3:5]).mean((0,1))).tolist(),
        yaw=float(abs(wrap(angles(p)-angles(v))).mean()))
def stats(q,a,t):
    result=report(q,a,t)
    # F1 values are for the common ridge readout. Not outputs of the six-axis head.
    e=abs(a-t[:,:,-6:])
    e[:,:,5]=abs(wrap(a[:,:,5]-t[:,:,-1]))
    result['common_mae']=float((e/[1,1,1,48,85,180]).mean())
    result['shift_mae']=float(e[:,:,:3].mean())
    result['rot_norm']=float((e[:,:,3:]/[48,85,180]).mean())
    return result
def load_model(tag,which):
    kind=tag.split('_')[0]
    net=Net(kind)
    net.load_state_dict(torch.load(H/tag/f'{which}.pt',map_location='cpu',weights_only=True))
    return net.eval().cuda()
@torch.no_grad()
def extract(net,x,selected,second):
    zz=np.zeros((n,60,96),'f')
    aa=np.zeros((n,240,7),'f')
    hh=np.zeros((n,240,2),'f')
    for sl in range(0,len(selected),16):
        ix=selected[sl:sl+16]
        p,a,z,_=net(x[ix].cuda(),second=second)
        zz[ix]=z.cpu().numpy()
        hh[ix]=p[:,:,36:].cpu().numpy()
        if second:aa[ix]=a.cpu().numpy()
    return zz,aa,hh
@torch.inference_mode()
def run(tag,x):
    home=H/tag
    hist=json.loads((home/'joint.json').read_text())
    assert len(hist)==12 and hist[-1]['step']==1500
    selected=min(hist,key=lambda r:r['dev'][-1])
    out=dict(best_step=selected['step'],dev=selected['dev'],final_dev=hist[-1]['dev'])
    tg=target(torch.from_numpy(truth)).numpy()
    all_targets=np.concatenate([tg,physical,truth[:,:,:32]],axis=2)
    predictions={}
    for phase in ('pre','best','joint'):
        net=load_model(tag,phase)
        out['trainable']=sum(p.numel() for p in net.parameters())
        second=phase!='pre'
        ix=np.arange(L) if not second else np.arange(n) if phase=='best' else np.arange(D,L)
        z,a,h=extract(net,x,ix,second)
        del net
        if phase=='joint':
            final=toaxes(a[test]);predictions['final']=final
            out['fixed_step_axes']=stats(predictions['probe_q'],final,truth[test])['axes']
            continue
        trainidx=np.arange(N) if not second else trainrows
        pred=fit_ridge(z,all_targets,trainidx)
        readout=toaxes(pred[:,:,:7])
        q=np.clip(pred[:,:,14:],-1.,1.)
        assert np.isfinite(q).all() and np.isfinite(readout).all()
        pose=pred[:,:,7:14]
        out[phase+'_physical_probe']=score_pose(pose)
        out[phase+'_probe']=stats(q,readout,truth[test])
        predictions[phase+'_probe']=readout
        predictions[phase+'_pose']=pose
        predictions[phase+'_q']=q
        a1=np.rad2deg(np.arctan2(h[test][:,:,0],h[test][:,:,1]))
        a2=np.rad2deg(np.arctan2(physical[test][:,:,5],physical[test][:,:,6]))
        out[phase+'_hip_heading']=float(abs(wrap(a1-a2)).mean())
        if second:
            pred_axes=toaxes(a[test])
            out['test']=stats(q,pred_axes,truth[test])
            out['held_garments']=stats(q[:,...][65:],pred_axes[65:],truth[test][65:])
            predictions.update(axes=pred_axes,probe_q=q)
            assert np.allclose(quality(torch.tensor(a[N:D]),torch.tensor(truth[N:D])).tolist(),out['dev'],atol=.025)
        print(tag,phase,'probe',np.round(out[phase+'_probe']['axes'],4),'physical',out[phase+'_physical_probe']['yaw'],flush=True)
    # z for the full-batch test pass may differ a little from the isolated final evaluation due to kernels.
    assert np.isfinite(predictions['axes']).all()
    np.savez(home/'prediction.npz',ids=lab['ids'][test],names=lab['names'],**predictions)
    (home/'test.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    result=out['test']
    print(tag,out['best_step'],np.round(result['axes'],4),result['yaw_motion_turning'],result['macro'],flush=True)
if __name__=='__main__':
    kind=sys.argv[1]
    assert kind in ('vj','rx')
    x=read(kind,np.arange(n))
    for task in ('geo','sem'):run(kind+'_'+task,x)

