"""Shared automatic crop. Cache only the RGB field, never feed landmarks to the student."""
import numpy as np,sys,json,time,cv2,subprocess
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
O=H.parent;W=O.parent/'work';P=W/'local_torso'
P.mkdir(exist_ok=True)
(P/'patch').mkdir(exist_ok=True)
lab=np.load(W/'semantic_v4/labels.npz')
jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
N=int(lab['train_end']);D=int(lab['dev_end'])
ids=lab['source_rows']
refs=json.loads((O/'semantic_v4/samples/index.json').read_text(encoding='utf8'))
rows=list(map(int,ids))+[r['row'] for r in refs if r['row'] not in ids]
real=['hip','occlusion','wide','first','second']
def rgb(i):
    c=jobs[i];k=c['bank']
    if k=='full':
        x=np.load(W/f"distill/full/{c['id']}.npy").reshape(60,192,112,4,3).transpose(0,3,1,2,4).reshape(240,192,112,3)
        return x[:,:,2:-2].copy()
    f=W/f"pure/held/{c['id']}_{k[-2:]}.npy" if k.startswith('full') else W/k/f"{c['index']}.npy"
    return np.load(f)
def localize(ims,net):
    h,w=ims.shape[1:3]
    scale=min(192/w,256/h)
    m=np.array([[scale,0,96-w*scale/2],[0,scale,128-h*scale/2]])
    inp=np.stack([cv2.warpAffine(im,m,(192,256),borderMode=cv2.BORDER_REPLICATE) for im in ims])
    patch=(inp.astype('f')-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
    x,y=net.run([v.name for v in net.get_outputs()[:2]],{'input':np.ascontiguousarray(patch.transpose(0,3,1,2))})
    joints=(np.stack([x.argmax(2),y.argmax(2)],2)*.5-m[:,2])/scale
    conf=np.minimum(x.max(2),y.max(2))
    pick=[5,6,11,12]
    return np.concatenate([joints[:,pick],conf[:,pick,None]],2)
def boxes(z,ts,n,w,h):
    sh=z[:,:2,:2].mean(1);pel=z[:,2:,:2].mean(1)
    length=np.linalg.norm(sh-pel,axis=1)
    good=(z[:,:,2].min(1)>.32)&(length>h*.065)&(length<h*.54)
    if not good.any():return np.tile([w*.5,h*.5,h*.49],(n,1)),good
    def interp(x):
        return np.interp(np.arange(n),ts[good],x[good])
    # Suppress crop jitter; keep rhythmic gestures relative to the slow center.
    a=sh*.38+pel*.62
    med=np.percentile(length[good],65)
    l=gaussian_filter1d(interp(np.clip(length,med*.75,med*1.35)),14,mode='nearest')
    center=np.stack([gaussian_filter1d(interp(u),4.3,mode='nearest') for u in a.T],1)
    return np.column_stack([center,l*1.65]),good
def patches(ims,b):
    # 15 Hz. No pixels outside the square are available to the visual encoder.
    def crop(im,x,y,s):
        return cv2.warpAffine(im,np.float32([[s/112,0,x-s/2],[0,s/112,y-s/2]]),(112,112),
             flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=(127,127,127))
    return np.stack([crop(im,*bb) for im,bb in zip(ims[::2],b[::2])])
def one(i,x,net):
    ts=np.rint(np.linspace(0,239,25)).astype(int)
    z=localize(x[ts],net)
    b,good=boxes(z,ts,len(x),108,192)
    np.savez(P/f'patch/{i}.npz',rgb=patches(x,b),box=b.astype('f'),ok=good)
def movie(name,net):
    # Same framing as playback; fixed scale across every frame.
    src=O/f'motion_review/assets/{name}.mp4'
    n=len(np.load(O/f'semantic_v4/real/{name}.npz')['strength'])
    x=subprocess.check_output(['ffmpeg','-v','error','-i',str(src),'-vf','scale=216:384:flags=area','-an','-pix_fmt','rgb24','-f','rawvideo','-'])
    x=np.frombuffer(x,'u1').reshape(n,384,216,3)
    ts=np.unique(np.r_[np.arange(0,n,10),n-1])
    z=np.concatenate([localize(x[chunk.clip(0,n-1)],net) for chunk in np.pad(ts,(0,-len(ts)%25),mode='edge').reshape(-1,25)])[:len(ts)]
    b,good=boxes(z,ts,n,216,384)
    np.savez(P/f'patch/{name}.npz',rgb=patches(x,b),box=b.astype('f'),ok=good,ts=ts)
    print(name,n,good.mean(),np.median(b,axis=0),flush=True)
def main():
    sys.path.insert(0,str(O/'rtm_layers'))
    from extract import session,ort
    ort.preload_dlls();net=session('rtm')
    print(net.get_providers(),flush=True)
    t=time.time()
    for name in real:
        if not (P/f'patch/{name}.npz').exists():movie(name,net)
    order=[i for i in rows if not (P/f'patch/{i}.npz').exists()]
    with ThreadPoolExecutor(4) as pool:
        for lo in range(0,len(order),16):
            g=order[lo:lo+16]
            for i,x in zip(g,pool.map(rgb,g)):one(i,x,net)
            if lo%160==0:print(lo,len(order),time.time()-t,flush=True)
    print('done',time.time()-t)
if __name__=='__main__':main()
