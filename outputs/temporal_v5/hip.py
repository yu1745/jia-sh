"""One previously identified Korean dance clip, for activation diagnostics only."""
from sampling import *
import subprocess

def prepare():
    src=W/'validation/hip_front_back/source.mp4'
    data=subprocess.check_output(['ffmpeg','-v','error','-i',str(src),'-vf',
        r'select=not(mod(n\,2)),scale=224:378:flags=area,pad=224:384:0:3:color=0x808080',
        '-fps_mode','passthrough','-pix_fmt','rgb24','-an','-f','rawvideo','-'])
    rgb=np.frombuffer(data,'u1').reshape(1020,384,224,3).copy()
    starts=np.unique(np.r_[np.arange(0,len(rgb)-239,72),len(rgb)-240])
    assert np.array_equal(starts,np.load(ROOT.parent/'semantic_v4/real/hip.npz')['starts'])
    dst=CACHE/'hip.npz'
    if dst.exists():
        r=np.load(dst)
        assert r['sha'].item()==hashlib.sha256(data).hexdigest() and np.array_equal(r['starts'],starts)
        return
    net=Encoder('ABCD')
    x=np.stack([net.run(rgb[i:i+240]) for i in starts])
    assert np.isfinite(x).all()
    np.savez(CACHE/'hip.partial.npz',features=x,starts=starts,sha=hashlib.sha256(data).hexdigest())
    (CACHE/'hip.partial.npz').replace(dst)
    print(x.shape)

def evaluate():
    from experiment import load_model,predict
    from infer import combine
    x=np.load(CACHE/'hip.npz')
    features=x['features']
    names=list(lab['names'])
    tracks={}
    stats={}
    for i,k in enumerate('ABCD'):
        q=predict(load_model(k),torch.from_numpy(features[:,i]))[0]
        strength=combine(q,1020,x['starts'])
        tracks[k]=strength
        stats[k]={}
        for name in ('hip_twist','hip_side','hip_hike','chest_twist','level'):
            u=strength[:,names.index(name)]
            record={}
            for title,start,end in [('front',3,11),('hands_down',11,16.5),('rear',19,27)]:
                s=u[round(start*30):round(end*30)]
                record[title]=dict(mean_abs=float(abs(s).mean()),p95=float(np.percentile(abs(s),95)),
                                   active=float((abs(s)>=.35).mean()),std=float(s.std()))
            stats[k][name]=record
        print(k,'hip twist',[round(x['mean_abs'],4) for x in stats[k]['hip_twist'].values()])
    np.savez(CACHE/'hip_outputs.npz',names=names,**tracks)
    (ROOT/'hip_response.json').write_text(json.dumps(stats,indent=2,allow_nan=False))

if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        if '--evaluate' not in sys.argv:prepare()
        if '--prepare' not in sys.argv:evaluate()
