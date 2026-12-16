"""Audit only. Four held-out videos never enter a training path. No DINO features accessed."""
from compare import *
from scipy.ndimage import maximum_filter1d,minimum_filter1d
def keypoints():
    for k,f in [('first',B.parent/'real90.npz'),('second',B.parent/'real85.npz'),('occlusion',W/'leginputs.npz'),('wide',W/'dino_new.npz')]:
        a=np.load(f)
        z=a['points'] if 'points' in a else a['z']
        kp=torch.tensor(z[:,5:],device=D,dtype=torch.float32)
        kp[:, :,1]*=-1
        good=(kp[:,[0,1,6,7],2].amin(-1)>.60)&((kp[:,:,2]>.57).sum(-1)>=10)&(torch.tensor(a['scores'],device=D)>.4)
        yield k,kp,good
def screen(kp):
    # A diagnostic of visible 2D gestures. No torso or jump attenuation, no real-world tuning.
    def norm(x):return np.linalg.norm(x,axis=-1)
    def step(v,lo,hi):
        u=((v-lo)/(hi-lo)).clip(0,1)
        return u*u*(3-2*u)
    p=ev.cfg['arm_settings']
    kp=kp.cpu().numpy()
    z=gaussian_filter1d(kp[:,:,:2],1.05,axis=0,mode='nearest')
    a=z[:,:2];e=z[:,2:4];w=z[:,4:6]
    length=norm(e-a)+norm(w-e)
    # Use robust local scale to avoid exaggerating motion as limbs point toward camera.
    from scipy.ndimage import percentile_filter
    den=percentile_filter(length,80,size=(31,2),mode='nearest').clip(10)
    r=(.78*w+.22*e-a)/den[:,:,None]
    dx=r-gaussian_filter1d(r,p['baseline_s']*30,axis=0,mode='nearest')
    window=2*round(p['radius_s']*30)+1
    span=maximum_filter1d(r,window,axis=0)-minimum_filter1d(r,window,axis=0)
    swing=np.sign(dx)*step(abs(dx),*p['amplitude'])*step(span,*p['span'])
    ok=kp[:,:6,2].reshape(-1,3,2).min(1)>.5
    swing*=ok[:,:,None]
    y=swing.sum(1)/np.maximum(1.,np.abs(swing).sum(1))
    return gaussian_filter1d(y,30*ev.cfg['smoothing_s'],axis=0,mode='nearest')
@torch.inference_mode()
def run():
    output={}
    for variant in ['two_d','clean','robust','robust_balanced']:
        folder=P/('audit_'+variant)
        folder.mkdir(exist_ok=True)
        coverage={}
        if variant!='two_d':
            pose=load2(variant.removesuffix('_balanced')+'.pt')
            net=loadprobe('probe_teacher'+('_balanced' if 'balanced' in variant else ''),48)
        for k,kp,good in keypoints():
            n=len(kp)
            coverage[k]=dict(frames=n,accepted=int(good.sum()),ratio=float(good.float().mean()))
            if variant=='two_d':
                strength=np.zeros((n,13))
                strength[:,11:13]=screen(kp)
                np.savez(folder/f'{k}.npz',strength=strength)
            else:
                starts=np.load(B/f'real/{k}.npz')['starts']
                clips=kp[torch.tensor(starts,device=D)[:,None]+torch.arange(240,device=D)]
                pred=net(pose(inputs2(clips[...,:2],clips[...,2]))).cpu().numpy()
                raw=blend(pred,n,starts)
                np.savez(folder/f'{k}.npz',**verify_detail(raw,k))
        results=diagnostic(folder)
        if variant=='two_d':
            for key,group in results.items():
                results[key]={k:r for k,r in group.items() if k.startswith('arm_')}
        output[variant]=dict(audit=results,coverage=coverage)
        print(variant,results['lateral']['arm_side'],results['all']['arm_up'])
    (HERE/'pose_audit.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':run()
