"""V4, inference only. Controlled regional sensitivity on a held-out real clip."""
from predict import H,W,Model,torch,forward,convert,np,subprocess,sys,json
sys.path.insert(0,str(H.parents[1]/'checkpoint'))
import reproduce
from scipy.ndimage import gaussian_filter1d
@torch.inference_mode()
def run():
    net=Model()
    net.load_state_dict(torch.load(H/'best.pt',map_location='cpu',weights_only=True))
    net.eval().cuda()
    enc=reproduce.core()
    video=W/'validation/hip_front_back/source.mp4'
    frames=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf',
        r'select=not(mod(n\,2)),scale=224:378:flags=area,pad=224:384:0:3:color=0x808080',
        '-fps_mode','passthrough','-pix_fmt','rgb24','-an','-f','rawvideo','-'])
    rgb=np.frombuffer(frames,'u1').reshape(1020,384,224,3)
    ref=np.load(H/'real/hip.npz')
    ix=[2,13,15,30]
    a=ref['strength'][:,ix]
    def metrics(x):
        return dict(abs_mean=np.abs(x).mean(0).tolist(),sd=x.std(0).tolist())
    out=dict(order=['hip_side','hip_twist','hip_hike','weight_shift'],observed={},sensitivity={})
    for start,end in [(3,10),(11,16.5),(4,8),(20,24),(27,32)]:
        out['observed'][f'{start}-{end}']=metrics(a[round(30*start):round(30*end)])
    # Keep every context window contributing to 3–10s and the full smoothing radius.
    starts=ref['starts'][ref['starts']<310]
    end=int(starts[-1])+240
    def predict(x):
        z=torch.cat([reproduce.features_rgb(enc,x[i:i+240]).cpu() for i in starts])
        p=forward(net,z).numpy()
        w=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
        raw=np.zeros((end,p.shape[-1]))
        wt=np.zeros((end,1))
        for i,k in enumerate(starts):
            raw[k:k+240]+=p[i]*w
            wt[k:k+240]+=w
        q,_=convert(torch.tensor(gaussian_filter1d(raw/wt,1.3,axis=0),dtype=torch.float32))
        return q[90:300,ix]
    regions={'upper':[(72,152,112,208)],'center':[(72,152,222,318)],
        'flanks':[(24,64,222,318),(160,200,222,318)],'belt':[(24,200,222,318)]}
    base=predict(rgb[:end].copy())
    out['reproduction_max_abs_error']=float(np.max(abs(base-a[90:300])))
    assert out['reproduction_max_abs_error']<.01
    print(out['observed'])
    for variant in ('gray','frozen'):
        for name,boxes in regions.items():
            x=rgb[:end].copy()
            for l,r,t,b in boxes:
                x[:,t:b,l:r]=128 if variant=='gray' else rgb[90:300,t:b,l:r].mean(0).round().astype('u1')
            q=predict(x)
            m=metrics(q)
            m['relative_abs_change']=(np.abs(q).mean(0)/np.abs(base).mean(0)-1).tolist()
            m['corr_to_original']=[float(np.corrcoef(u,v)[0,1]) for u,v in zip(q.T,base.T)]
            out['sensitivity'][name+'_'+variant]=m
            print(name,variant,np.round(m['abs_mean'],3),np.round(m['relative_abs_change'],3))
    (H/'occlusion_probe.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
