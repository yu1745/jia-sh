"""One constant time offset per recording. Do not feed fitted offsets or 3D into the 2D/RGB inputs."""
import numpy as np,zipfile,io,json,sys
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
P=Path(__file__).resolve().parents[2]/'work/motion_bridge'
H=Path(__file__).resolve().parent
def get(z,k):
    src=next(s for s in z.namelist() if '/CSV_'+k+'/position.csv' in s)
    a=np.loadtxt(io.BytesIO(z.read(src)),delimiter=',',skiprows=1)
    j=a[:,2:].reshape(len(a),23,3)[:,[12,8,13,9,14,10,19,15,20,16,21,17]]
    assert abs((a[-1,1]-a[0,1])*.001-len(j)/240)<.10
    return gaussian_filter1d(j[:,:,[1,2,0]],1.5,axis=0)
def norm(x):
    mid=x[:,6:8].mean(1,keepdims=True)
    s=np.linalg.norm(x[:,:2].mean(1)-mid[:,0],axis=1)
    return (x-mid)/np.percentile(s,80)
def sync(j,key):
    # Compute once in raw sensor and pixel space. Fixed camera, no direction fitting.
    a=norm(j[:,:,:2]);b=norm(key[:,:,:2]*[1,-1])
    ts=np.arange(len(b))/25
    good=(key[:,:,2]>.5)&(ts[:,None]>.16)&(ts[:,None]<ts[-1]-.16)
    good[:,6:8]=False
    # Match the two distal arms relative to the shoulders and legs relative to hip.
    shifts=np.arange(-min(2.5,len(b)/25*.4),min(5.,len(j)/240*.65),.01)
    p=np.rint((shifts[:,None]+ts)*240).astype(int)
    ok=(p>=0)&(p<len(a))
    error=np.linalg.norm(a[p.clip(0,len(a)-1)]-b[None],axis=-1).clip(0,1.3)
    e=((error*ok[...,None]+.48*(~ok[...,None]))*good).sum((1,2))/good.sum()
    i=e.argmin()
    return float(shifts[i]),float(e[i]),float(e[np.argmin(abs(shifts))])
def make():
    z=zipfile.ZipFile(P/'verified.zip')
    keys=sorted((P/'keypoints').glob('*.npy'))
    out=[];audit=[]
    for f in keys:
        k=f.stem;j=get(z,k);kp=np.load(f);offset,err,zero=sync(j,kp)
        n=len(kp);seq=int(k[3])
        # Only the video duration controls padding or the center crop. No per-video tuning.
        t=np.arange(240)/30+(n/25-8)/2
        pix=np.rint(t*25).astype(int)
        frame=np.rint((t+offset)*240).astype(int)
        valid=(pix>=4)&(pix<n-4)&(frame>=0)&(frame<len(j))
        rgb=np.load(P/f'images/{k}.npy',mmap_mode='r')
        idx=pix.clip(4,n-5)
        if len(keys)==63:np.save(P/f'clips/{k}.npy',rgb[idx])
        m=j[frame.clip(0,len(j)-1)]
        out.append([m,kp[idx],valid,seq,k,(pix>=4)&(pix<n-4)])
        audit.append(dict(key=k,video_s=n/25,mocap_s=len(j)/240,offset_s=round(offset,3),norm_error=round(err,4),unaligned_error=round(zero,4),valid=int(valid.sum())))
    print(len(out),'median error matched/unaligned',np.median([[r['norm_error'],r['unaligned_error']] for r in audit],0))
    print('worst',sorted(audit,key=lambda r:-r['norm_error'])[:3])
    if len(keys)!=63:return
    (H/'sync.json').write_text(json.dumps(audit,indent=2))
    j,kp,valid,seq,keys,visible=map(np.stack,zip(*out))
    np.savez(P/'emokine.npz',j=j.astype('f'),kp=kp.astype('f'),valid=valid,seq=seq,keys=keys,visible=visible,train3d=j[seq<=6].astype('f'))
if __name__=='__main__':make()
