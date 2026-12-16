"""External diagnostic only. EMOKINE clips have paired motion capture, no six-axis human labels."""
from render import rx, inputnorm, encode, torch
from evaluate_factor import load_model, toaxes, report, tags, wrap
from dataset import *
from isolation import score

from scipy.ndimage import gaussian_filter1d

def reference(data):
    truth=[];heading=[]
    for j,valid in zip(data['j'],data['valid']):
        z=np.zeros((240,17,3))
        z[:,5:]=j
        z[:,:5]=j[:,:2].mean(1,keepdims=True)
        a,b=np.flatnonzero(valid)[[0,-1]]
        z[:a]=z[a];z[b+1:]=z[b]
        x,h,axes=score(z,visible=slice(a,b+1))
        truth.append(np.column_stack([x,np.sin(np.radians(h)),np.cos(np.radians(h)),axes]))
        line=gaussian_filter1d(z[:,11]-z[:,12],1.55,axis=0,mode='nearest')
        heading.append(np.degrees(np.arctan2(-line[:,2],line[:,0])))
    return np.array(truth),np.array(heading)
@torch.inference_mode()
def paired():
    data=np.load(W/'motion_bridge/emokine.npz')
    files=sorted((W/'motion_bridge/clips').glob('*.npy'))
    assert np.array_equal(data['keys'],[f.stem for f in files])
    t,h=reference(data)
    valid=data['valid']
    out=dict(clips=len(files),sequences=int(len(np.unique(data['seq']))),frames=int(valid.sum()),runs={})
    path=P/'paired_rx.npy'
    if not path.exists():
        net=rx().eval()
        mean,std=inputnorm()
        values=[]
        for f in files:
            x=torch.from_numpy(np.load(f)).cuda()
            values.append(torch.cat([encode(a,net,mean,std) for a in x.split(80)]).cpu())
        tmp=P/'paired_temp.npy'
        np.save(tmp,torch.stack(values).numpy())
        tmp.replace(path)
        del net
    if '--prepare' in __import__('sys').argv:return
    for tag in tags:
        x=torch.from_numpy(np.load(path if tag.startswith('rx') else W/'semantic_v3/paired.npy'))
        net=load_model(tag,'best')
        pred=[net(b.cuda(),second=True)[:2] for b in x.split(8)]
        p,a=[torch.cat(v).cpu().numpy() for v in zip(*pred)]
        axes=toaxes(a)
        r=report(np.zeros_like(t[:,:,:32]),axes,t,valid)
        hip=abs(wrap(np.degrees(np.arctan2(p[:,:,36],p[:,:,37]))-h))
        yaw=abs(wrap(axes[:,:,-1]-t[:,:,-1]))
        groups=[valid&(data['seq']==k)[:,None] for k in np.unique(data['seq'])]
        row={k:r[k] for k in ['axes','turning_pairs','yaw_motion_turning','yaw_motion_1s','flip_rate']}
        row['hip_mae']=float(hip[valid].mean())
        row['yaw_by_sequence']=[float(yaw[g].mean()) for g in groups]
        out['runs'][tag]=row
        print(tag,np.round(row['axes'],4),round(row['hip_mae'],3),row['yaw_motion_turning'],flush=True)
    (H/'paired_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':paired()
