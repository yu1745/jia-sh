"""Dual-camera indoor preview and random review sheet for version 2."""
from primitive_bank import cv2,torch,Renderer,draw,spec,replay,movie
from check_support_stream import OUT
import primitive_v2 as v2
import numpy as np
from pathlib import Path
import json,subprocess

def annotated(x,label):
    x=x.copy()
    for color,thick in [((28,32,35),3),((248,255,255),1)]:
        cv2.putText(x,label,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.42,color,thick,cv2.LINE_AA)
    return x

def preview(ren):
    # The same pose sequence drives both views. The camera never follows the pelvis.
    stories=[
        ('05','side_step,half_kneel,tripod,hop',[-.27,1.30]),
        ('03','turn,sit_back,rock,forward_jump',[-.6,1.0]),
        ('07','dance,jumping_jack,floor_flow,arc,lateral_jump',[.48,-1.15]),
    ]
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','448x384',
         '-r','30','-i','-','-vf','scale=896:768:flags=lanczos','-c:v','libx264','-preset','veryfast',
         '-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'duet.mp4')]
    sheet=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
        for i,(body,ops,thetas) in enumerate(stories):
            cfg=v2.v1.appearance(12587,i)
            cfg.update(body=body,theta=thetas[0],distance=3.37)
            r=v2.generate(12587,i,720,ops,cfg=cfg)
            path=OUT/f'scene_{i+1}'
            desc=spec(r)
            desc['review_angles']=thetas
            path.with_suffix('.json').write_text(json.dumps(desc,allow_nan=False,indent=2),'utf8')
            np.savez_compressed(path.with_suffix('.npz'),motion=r['motion'],**r['labels'][0],
                **{'contact_'+k:v for k,v in r['contacts'].items()})
            segments=r['plan']['phrases']
            picks=[]
            for p in segments:
                mid=(p['start']+p['end'])//2
                if 'knots' in p:
                    picks.extend(p['start']+t for t,k in p['knots'] if k in ['half','table','reach_L','open_R','sit','forward'])
                elif p['op'] in v2.jump.OPS:
                    air=np.where(r['contacts']['air'][0,p['start']:p['end']])[0]
                    picks.append(p['start']+air[min(4,len(air)-1)])
                else:picks.append(mid)
            ids=set(np.array(picks)[np.linspace(0,len(picks)-1,6).round().astype(int)])
            assert len(ids)==6
            views=[draw(ren,dict(r,appearance=dict(cfg,theta=a))) for a in thetas]
            # Do not interleave draw generators. Each holds its own renderer cache override.
            left=np.concatenate(list(views[0]))
            t=0;cells=[]
            for chunk in views[1]:
                for right in chunk:
                    p=next(p for p in segments if t<p['end'])
                    frame=np.hstack([left[t],right])
                    if t in ids:cells.append(cv2.resize(frame,(250,214),interpolation=cv2.INTER_AREA))
                    im=annotated(frame,f"{i+1}   {p['op'].replace('_',' ')}   {t/30:04.1f}s")
                    video.stdin.write(im.tobytes())
                    t+=1
            assert t==720
            sheet.extend([np.hstack(cells[:3]),np.hstack(cells[3:])])
            print(i,body,r['quality'][0]['warnings'],flush=True)
        video.stdin.close()
        if video.wait():raise RuntimeError('Preview encode failed')
    cv2.imwrite(str(OUT/'duet.jpg'),np.vstack(sheet)[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])

def random_review(ren):
    records=json.loads((OUT/'scores.json').read_text('utf8'))
    sample=json.loads((OUT/'audit.json').read_text('utf8'))['replay_ids']
    pictures=[]
    rows=[]
    for i in sample:
        r=replay(records[i])
        rows.append(r)
        x=np.concatenate(list(draw(ren,r)))
        ids=np.linspace(0,len(x)-1,9,dtype=int)[1:-1]
        air=np.flatnonzero(r['contacts']['air'][0])
        if len(air):
            peak=air[np.argmax(r['labels'][0]['pelvis'][air,1])]
            ids[abs(ids-peak).argmin()]=peak
        pictures.append(np.hstack([cv2.resize(annotated(x[t],f'{i} / {t}'),(120,206),
                                         interpolation=cv2.INTER_AREA) for t in ids]))
    for j in range(2):
        cv2.imwrite(str(OUT/f'sample_{j+1}.jpg'),np.vstack(pictures[6*j:6*j+6])[:,:,::-1])
    movie(ren,rows,OUT/'sample.mp4')

if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    ren=Renderer(indoor=True)
    try:
        preview(ren)
        random_review(ren)
    finally:ren.close()
