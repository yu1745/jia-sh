"""Single fixed 9:16 camera per clip, full-body coverage over 100 frames."""
from pathlib import Path
import numpy as np,cv2,subprocess,os,json
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
os.chdir(W)
F=W/'portrait_gpu'
F.mkdir(exist_ok=True)
def fit(c):
    k=c['id'];a=c['theta'];co,si=np.cos(a),np.sin(a)
    M=np.array([[co,0,si],[0,1,0],[-si,0,co]])
    j=np.fromfile(W/f'motion/{k}.bin','f').reshape(-1,17,3)@M.T
    d=c['distance'];h=c['height'];aim=c['aim']
    pitch=np.arctan2(aim-h,d)
    rng=np.random.default_rng(c['seed'])
    candidates=np.r_[c['start'],rng.integers(0,len(j)-100,400)]
    # Favor natural close framing. Do not select by depth motion.
    best=999
    for start in candidates:
        x,y,z=(j[start:start+100]-[0,h,-d]).transpose(2,0,1)
        Z=z*np.cos(pitch)+y*np.sin(pitch)
        if Z.min()<1:continue
        Y=y*np.cos(pitch)-z*np.sin(pitch)
        X0=(x.min()+x.max())*.5
        R=np.array([.16,.13,.13,.11,.14,.1,.1,.085,.085,.155,.155,.13,.13,.105,.105,.14,.14])
        span=max(2.07,2.06*d*((abs(x-X0)+R)/Z).max()*16/9,2.06*d*((abs(Y)+R)/Z).max())
        if span<best:best=span;pick=(int(start),float(X0))
        if span<=2.36 and all(abs(start-v)>=60 for v in used.get(k,[])):break
    else:start,X0=pick;span=best
    used.setdefault(k,[]).append(start)
    c.update(start=int(start),offset=float(X0),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),span=float(span),bg='curtain',cut=None)
def patch(src,dst,*edits):
    text=Path(src).read_text(encoding='utf-8-sig')
    for key,value in edits:
        assert key in text,key
        text=text.replace(key,value)
    Path(dst).write_text(text,encoding='utf8')
if __name__=='__main__':
    used={}
    jobs=json.loads((H.parent/'rgb/portrait.json').read_text())
    if (H/'jobs.json').exists():jobs=json.loads((H/'jobs.json').read_text())
    else:
        for c in jobs:fit(c)
    print('span',np.percentile([c['span'] for c in jobs],[0,50,95,100]))
    (H/'jobs.json').write_text(json.dumps(jobs,indent=1))
    patch('lens.js','portrait_gpu.js',('cam.lookAt(0,cfg.aim,0);cam.clearViewOffset()',"""cam.position.x+=cfg.offset*Math.cos(angle);cam.position.z-=cfg.offset*Math.sin(angle);
  cam.lookAt(cfg.offset*Math.cos(angle),cfg.aim,-cfg.offset*Math.sin(angle));cam.clearViewOffset()"""))
    patch('lens_build.cjs','portrait_build.cjs',('lens.js','portrait_gpu.js'),('lens.html','portrait_gpu.html'))
    patch('lens.cjs','portrait_worker.cjs',('lens.html','portrait_gpu.html'),('../outputs/rgb/portrait.json','../outputs/portrait_gpu/jobs.json'),("const f='rgb/'+(mode==='far'?'':mode)+c.seed","const f='portrait_gpu/'+c.seed"))
    subprocess.run(['node','portrait_build.cjs'],check=True)
    subprocess.run(['node','portrait_worker.cjs','portrait'],check=True)

