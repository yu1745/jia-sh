"""Fixed-camera lower boundary from the VMD rig. Keep the whole window for low poses."""
from pathlib import Path
import numpy as np,json,sys,time
H=Path(__file__).resolve().parent
P=H.parents[1]/'work/rtm_layers'
A=H/'knee';B=P/'knee'
for path in [A,B]:path.mkdir(exist_ok=True)
jobs=json.loads((H/'jobs.json').read_text())
def rule(i,c):
    rig=np.memmap(P.parent/f"sixh/motion/{c['id']}.bin",'f','r',offset=c['start']*204,shape=(100,17,3))
    hip=rig[:,11:13,1].mean(1)
    knee=rig[:,13:15,1]
    thigh=rig[:,11:13]-rig[:,13:15];shin=rig[:,13:15]-rig[:,15:17]
    cosine=(thigh*shin).sum(-1)/(np.linalg.norm(thigh,axis=2)*np.linalg.norm(shin,axis=2)).clip(1e-8)
    bent=(cosine<=np.cos(np.deg2rad(50))).all(axis=1)
    low=(hip<.725)|((hip-knee.mean(1))<.245)|((hip-rig[:,15:17,1].min(1))<.59)|bent
    d=c['distance'];th=c['theta']
    dep=d+np.cos(th)*(rig[:,13:15,2]-c['delta'][2])-np.sin(th)*(rig[:,13:15,0]-c['delta'][0])
    y=96+(c['height']-knee)*192*d/(dep*c['span'])
    with np.load(P/f'full/{i}.npz') as f:
        box=f['crops'];z=f['z']
        est=(z[:,13:15,1]-112)/224*box[:,2:]+box[:,1:2]
    # Check every source frame and the measured full-frame RTM knees; never move the edge with time.
    bottom=min(192,int(np.ceil(max(y.max(),est.max())))+int(np.random.default_rng(i+186).integers(6,17)))
    if low.any() or bottom>186:bottom=192
    assert bottom==192 or (not low.any() and bottom-y.max()>=5.99 and bottom-est.max()>=5.99)
    return dict(i=i,id=c['id'],role=c['role'],bottom=bottom,low=bool(low.any()),max_knee=float(y.max()),observed=float(est.max()),min_hip=float(hip.min()))
def build():
    meta=[rule(i,c) for i,c in enumerate(jobs)]
    (A/'windows.json').write_text(json.dumps(meta))
    for role in ['train','dev','test']:
        r=[v for v in meta if v['role']==role];cuts=[v['bottom'] for v in r if v['bottom']<192]
        print(role,len(r),len(cuts),sum(v['low'] for v in r),np.percentile(cuts,[0,50,100]),flush=True)
def extract():
    from extract import Extract,write
    ext=Extract();start=time.time()
    for j,r in enumerate(cuts()):
        i=r['i'];dest=B/f'{i}.npz'
        if dest.exists():continue
        ims=np.load(P/f'frames/{i}.npy')[:,:r['bottom'],:,::-1].copy()
        a=ext(ims);write(dest,dict(height=r['bottom'],**{k:a[k] for k in ('z','crops','score','D')}))
        if j%100==0:print('extract',j,round(time.time()-start,1),flush=True)
def cuts():
    return [v for v in json.loads((A/'windows.json').read_text()) if v['bottom']<192]
if __name__=='__main__':
    build()
    if 'plan' not in sys.argv:extract()
