"""One full-clip CSV/NPZ per example and an offline scrubber with six-second excerpts."""
from score import *

cfg=config()
top=json.loads((H/'candidates.json').read_text())
clips=[]
for name in cfg['rules']:
    rec=top[name][0]
    k,f=rec['id'],rec['frame']
    j=source(k)
    r=score(j,cfg)
    save(H/'examples'/str(k),r,cfg)
    s=slice(f-90,f+90)
    pad=round(4*cfg['smoothing_s']*30)
    q=j[s].copy()
    # Display coordinates only. Keep vertical movement, follow horizontal travel slowly.
    root=q[:,11:13].mean(1)
    center=gaussian_filter1d(root,12,axis=0)
    center[:,1]=np.percentile(q[:,15:,1],8)-.09
    q-=center[:,None]
    clips.append(dict(key=name,id=k,start=f-90,pos=np.rint(q*1000).astype(int).tolist(),
        axes=r['axes'][s].round(5).tolist(),strength=r['strength'][s].round(5).tolist(),
        raw=np.pad(r['auto'],((pad,pad),(0,0)),mode='edge')[f-90:f+90+2*pad].round(8).tolist(),
        heading=r['heading'][s].round(7).tolist()))
(H/'index.html').write_text((H/'template.html').read_text(encoding='utf8')
    .replace('__CLIPS__',json.dumps(clips,separators=(',',':')))
    .replace('__EDIT__',(H/'edit.js').read_text(encoding='utf8'))
    .replace('__CFG__',json.dumps(cfg,ensure_ascii=False)),encoding='utf8')
