from pathlib import Path
import numpy as np,json,os,subprocess
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';os.chdir(W);P=W/'token_scale'
configs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())[48:]
sources=json.loads((H/'sources.json').read_text())
rng=np.random.default_rng(108)
jobs=[]
for k in sources:
    a=np.fromfile(P/f'{k}.bin','f').reshape(400,17,3)
    for start in range(0,400,100):
        c=configs[int(rng.integers(len(configs)))].copy()
        co,si=np.cos(c['theta']),np.sin(c['theta'])
        d,h=c['distance'],c['height']
        pitch=np.arctan2(c['aim']-h,d)
        x,y,z=(a[start:start+100]@np.array([[co,0,-si],[0,1,0],[si,0,co]])-[0,h,-d]).transpose(2,0,1)
        Z=z*np.cos(pitch)+y*np.sin(pitch)
        if Z.min()<1:continue
        Y=y*np.cos(pitch)-z*np.sin(pitch)
        offset=(x.min()+x.max())*.5
        R=np.array([.16,.13,.13,.11,.14,.1,.1,.085,.085,.155,.155,.13,.13,.105,.105,.14,.14])
        span=max(2.12,2.15*d*((abs(x-offset)+R)/Z).max()*16/9,2.15*d*((abs(Y)+R)/Z).max())
        if not span<4:continue
        c.update(id=int(k),start=start,offset=float(offset),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),span=float(span),bgseed=c['seed'],seed=800000+len(jobs))
        jobs.append(c)
print(len(jobs),'windows',flush=True)
(P/'candidate.json').write_text(json.dumps(jobs))
s=Path('portrait_build.cjs').read_text().replace('portrait_gpu.html','token_scale/page.html').replace("...'15':","...'15':")
s=s.replace("...JSON.parse(read('multiclips.txt'))","...JSON.parse(read('token_scale/clips.json')),'1':JSON.parse(read('multiclips.txt'))['1'],'3':JSON.parse(read('multiclips.txt'))['3'],'12':JSON.parse(read('multiclips.txt'))['12']")
(P/'build.cjs').write_text(s)
s=Path('portrait_worker.cjs').read_text().replace('portrait_gpu.html','token_scale/page.html').replace('../outputs/portrait_gpu/jobs.json','token_scale/candidate.json').replace("'portrait_gpu/'","'token_scale/'").replace("mode+c.seed","mode+c.bgseed")
(P/'worker.cjs').write_text(s)
subprocess.run(['node','token_scale/build.cjs'],check=True)
subprocess.run(['node','token_scale/worker.cjs','portrait'],check=True)
