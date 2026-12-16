"""Run frozen video pipeline and cache the actual input DINO features for paired evaluation."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'outputs/training'))
import video6,visual_depth
from multiview import target,HERE
torch.set_num_threads(3)
root=Path(__file__).parent/'test15'
actual=visual_depth.infer
def cache(z,box,vis,**kw):
    np.save(prefix.with_suffix('.npy'),vis)
    return actual(z,box,vis,**kw)
visual_depth.infer=cache
for start in (300,1500,3000,4200):
 for side in (0,1):
    prefix=root/f'{start}_{side}'
    path=prefix.with_suffix('.mp4')
    for _ in range(120):
        if path.exists() and path.stat().st_size>10000:break
        time.sleep(1)
    time.sleep(.5)
    if not prefix.with_suffix('.npz').exists():video6.process(path,prefix,34,'visual_depth')
    a=np.load(prefix.with_suffix('.npz'))
    t=-target(15,np.arange(start,start+180),side*np.pi/2)[0][:,2]
    d=np.array(json.loads(prefix.with_suffix('.json').read_text()))[:,-1]
    assert np.max(abs(t+(d-d[0])/.105))<.001
    print(start,side,len(t),abs(t+a['xyz'][:,2]).mean(),np.ptp(t),np.ptp(a['xyz'][:,2]),flush=True)
