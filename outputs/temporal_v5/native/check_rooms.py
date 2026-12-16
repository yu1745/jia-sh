"""Audit all shoe tracks, then render a small subset. No video encoder or training."""
from collections import Counter
import json
import numpy as np
from bench import recipes,ids,clock,HERE
from native_gl import Renderer,motion
from rooms import STYLES,setting
from contact import ground,align_targets

def check():
    configs=list(map(setting,recipes))
    counts=Counter(k for k,_ in configs)
    assert set(counts)==set(STYLES) and len(set(configs))==len(recipes)
    assert all(c['height']==c['aim'] for c in recipes)
    m=Renderer()
    try:
        tracks=[]
        for c in recipes:
            rig,_=m.load(c['wear'])
            data,drift=align_targets(rig,motion(c))
            centers,track=ground(rig,rig.matrices(data),data)
            track['drift']=drift
            assert np.isfinite(centers).all()
            tracks.append(track)
        a={k:np.stack([t[k] for t in tracks]) for k in tracks[0]}
        stance=a['lift']<=.022
        assert np.isfinite(a['after']).all() and a['after'].min()>-1e-5
        assert np.max(abs(a['after'][stance]))<1e-5
        assert a['after'][102].max()>.4 and a['after'][1138].max()>.4
        # Triage only. Do not silently drop windows or modify the supervision.
        review=[]
        for i,correction in enumerate(a['correction']):
            peak=int(abs(correction).argmax())
            delta=float(abs(np.diff(correction)).max())
            drift=float(a['drift'][i].max())
            if abs(correction[peak])>.15 or delta>.075 or drift>.15:
                review.append(dict(row=i,motion=recipes[i]['id'],start=recipes[i]['start'],
                    frame=peak,correction_mm=round(float(correction[peak])*1000,2),
                    max_change_mm=round(delta*1000,2),ankle_shift_mm=round(drift*1000,2)))
        review.sort(key=lambda t:-abs(t['correction_mm']))
        from bench import TEMP
        (TEMP/'contact_review.json').write_text(json.dumps(review,indent=2))
        samples=ids()+[102,1138]+[next(i for i,s in enumerate(configs) if s[0]==k) for k in STYLES]
        timings=[]
        first=None
        for i in samples:
            start=clock()
            x=m.render(recipes[i])
            timings.append(1000*(clock()-start))
            assert m.indoor.style==configs[i][0]
            assert x.shape==(240,384,224,3) and np.all(x[:,:,:4]==127) and np.all(x[:,:,-4:]==127)
            assert np.std(x[::20,:,4:-4])>5
            if first is None:first=x.copy()
        assert np.array_equal(first,m.render(recipes[samples[0]]))
        def mm(x):return np.round(1000*np.percentile(abs(x),[50,95,99,100]),3).tolist()
        report=dict(gpu=m.device,styles=counts,windows=len(recipes),rigs=sorted(m.cache),
            unique_seeds=len(set(configs)),frames=stance.size,estimated_stance=int(stance.sum()),
            percentile=[50,95,99,100],before_stance_mm=mm(a['before'][stance]),
            after_stance_mm=mm(a['after'][stance]),correction_mm=mm(a['correction']),
            frame_delta_correction_mm=mm(np.diff(a['correction'],axis=1)),
            drift_frames=int((a['drift']>0).sum()),drift_mm=mm(a['drift']),
            jump_peak_mm={str(i):round(float(a['after'][i].max())*1000,1) for i in (102,1138)},
            review_windows=len(review),rendered=len(samples),repeat_equal=True,
            ms_per_window=round(float(np.mean(timings[4:20])),2))
        print(json.dumps(report,indent=2))
        (HERE/'rooms_check.json').write_text(json.dumps(report,indent=2)+'\n',newline='\n')
    finally:m.close()

if __name__=='__main__':check()
