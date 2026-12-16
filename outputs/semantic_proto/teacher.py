"""Second seed bank. Keep the v1 scorer, its thresholds and its review intact."""
from pathlib import Path
import numpy as np,sys,json
from scipy.ndimage import maximum_filter1d,minimum_filter1d,gaussian_filter1d
BASE=Path(__file__).resolve().parent
OUT=BASE.parent
WORK=OUT.parent/'work'
TMP=WORK/'semantic_proto'
TMP.mkdir(exist_ok=True)
sys.path.insert(0,str(OUT/'semantic6'))
import score as seed

def config():
    cfg=seed.config()
    extra=json.loads((BASE/'arms.json').read_text(encoding='utf8'))
    cfg['rules'].update(extra['rules'])
    cfg['arm_settings']=extra['settings']
    cfg['version']=2
    return cfg

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)

def detect(j,cfg,fps=30):
    scores,heading,cues=seed.detect(j,cfg,fps)
    z=gaussian_filter1d(j.astype(float),fps*.035,axis=0,mode='nearest')
    shoulders,elbows,wrists=z[:,5:7],z[:,7:9],z[:,9:11]
    left=unit(shoulders[:,0]-shoulders[:,1])
    spine=shoulders.mean(1)-z[:,11:13].mean(1)
    up=unit(spine-left*seed.dot(spine,left)[:,None])
    arm=seed.norm(elbows-shoulders)+seed.norm(wrists-elbows)
    distal=(.78*wrists+.22*elbows-shoulders)/np.maximum(arm[:,:,None],1e-6)
    p=cfg['arm_settings']
    window=2*round(p['radius_s']*fps)+1
    # Compare each hand to its own local neutral. A held arm alone does not count.
    for name,basis in [('arm_side',left),('arm_up',up)]:
        a=seed.dot(distal,basis[:,None])
        dx=a-gaussian_filter1d(a,p['baseline_s']*fps,axis=0,mode='nearest')
        span=maximum_filter1d(a,window,axis=0)-minimum_filter1d(a,window,axis=0)
        swing=np.sign(dx)*seed.smoothstep(abs(dx),*p['amplitude'])*seed.smoothstep(span,*p['span'])
        # One large arm or two co-directed arms contribute. Balanced opposing motions cancel.
        val=swing.sum(1)/np.maximum(1.,np.abs(swing).sum(1))
        if name=='arm_side':
            val*=1-.65*np.maximum(abs(scores['chest_side']),abs(scores['side_reach']))
        else:
            val*=1-.60*np.maximum(scores['jump'],scores['squat'])
        val*=1-.40*abs(scores['turn'])
        scores[name]=val
        cues[name+'_span']=span.max(1)
    return scores,heading,cues

def score(j,cfg,fps=30,overrides=(),theta=0.):
    scores,h,cues=detect(j,cfg,fps)
    h-=np.degrees(theta)
    names=list(cfg['rules'])
    x,v=seed.combine(scores,h,cfg,fps,overrides)
    return dict(axes=v,strength=x,auto=np.stack([scores[n] for n in names],1),heading=h,
                names=np.array(names),cues=np.column_stack(list(cues.values())),cue_names=np.array(list(cues)),fps=float(fps))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--out',required=True)
    parser.add_argument('--annotations',type=Path)
    p=parser.parse_args()
    cfg=config()
    ann=json.loads(p.annotations.read_text(encoding='utf8')) if p.annotations else []
    seed.save(p.out,score(seed.source(p.source),cfg,overrides=ann),cfg)
