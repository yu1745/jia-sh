"""Warm render + RGB readback in a single process, followed by full-clip pixel checks."""
from bench import *
import cv2
from native_gl import Renderer
m=Renderer(indoor=False)
rows=ids()
assert rows==json.loads((TEMP/'legacy.json').read_text())['rows']
for wear in {c['wear'] for c in recipes}:m.load(wear)
times=[]; clips={}
for j,i in enumerate(rows):
    t=clock()
    clips[i]=m.render(recipes[i])
    times.append(list(m.times)+[(clock()-t)*1000])
m.close()
stats=np.mean(times[4:],axis=0)
print('CPU setup, submit, GPU wait+read, total ms',stats,flush=True)
results=[]
for i,x in clips.items():
    ref=np.load(TEMP/f'{i}.npy',mmap_mode='r')
    assert x.shape==ref.shape==(240,384,224,3) and np.all(x[:,:,:4]==127) and np.all(x[:,:,-4:]==127)
    d=cv2.absdiff(x.reshape(-1,224,3),ref.reshape(-1,224,3)).reshape(240,-1)
    # Foreground proxy using pixels that vary over the reference frames.
    mask=(np.ptp(ref[::12],axis=0).max(2)>20)
    results.append(dict(row=i,wear=recipes[i]['wear'],mae=float(d.mean()),worst_frame=float(d.mean(1).max()),
        changed_area_mae=float(d.reshape(x.shape)[::10,mask,:].mean()),over20=float((d>20).mean())))
    print(results[-1])
report=dict(legacy=json.loads((TEMP/'legacy.json').read_text()),setup_ms=stats[0],submit_ms=stats[1],read_wait_ms=stats[2],
            native_ms=stats[3],mean_mae=np.mean([r['mae'] for r in results]),samples=results)
(HERE/'render_check.json').write_text(json.dumps(report,indent=2,allow_nan=False),newline='\n')
