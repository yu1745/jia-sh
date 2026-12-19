"""One time-invariant portrait crop for the wide occlusion clip. No tracking during prediction."""
from grid5_model import torch,np,read,atomic,SAVE
from grid5_data import STORE
from scale_real import encoder,encode,pool,real_grid
import cv2,subprocess
from pathlib import Path
CROP=STORE/'black_portrait.npz'

def bounds():
    base=SAVE.parent
    path=base/'v2/black.mp4'
    cap=cv2.VideoCapture(str(path))
    n=int(cap.get(7));assert cap.get(5)==30
    frames=[]
    for i in np.linspace(0,n-1,24).astype(int):
        cap.set(1,int(i))
        ok,fr=cap.read()
        if ok:frames.append(fr)
    cap.release()
    # Ignore embedded letterbox/logo by testing only the central columns.
    rgb=np.stack(frames)
    h,w=rgb.shape[1:3]
    rows=np.where(np.median(rgb[:,:,w//4:3*w//4],axis=(0,2,3))>10)[0]
    top=int(rows.min())//2*2
    height=(int(rows.max())+1-top)//2*2
    width=round(height*224/384/2)*2
    pose=np.array(read(base/'natural/black.json'))
    center=float(np.median(pose[:,2]))
    left=int((w*center-width/2)//2*2)
    assert 0<left and left+width<w and height>=.7*h and top+height<=h
    return path,n,dict(width=width,height=height,left=left,top=top,source_width=w,source_height=h)

@torch.inference_mode()
def extract():
    torch.set_num_threads(3)
    path,n,c=bounds()
    print(c,flush=True)
    opt='crop={width}:{height}:{left}:{top},scale=224:384:flags=area'.format(**c)
    rgb=np.frombuffer(subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-vf',opt,
        '-pix_fmt','rgb24','-an','-f','rawvideo','-']),'u1').reshape(-1,384,224,3)
    assert len(rgb)==n
    with np.load(real_grid('black')) as a:
        assert int(a['n'])==n
        starts=a['starts']
    cv2.imwrite(str(SAVE/'crop.jpg'),np.hstack([rgb[2370+i] for i in [-24,-12,0,12,24]])[:,:,::-1])
    e=encoder()
    x=torch.cat([pool(encode(e,rgb[t:t+240])).cpu() for t in starts])
    assert x.shape==(len(starts),30,84,768) and x.isfinite().all()
    tmp=CROP.with_suffix('.tmp.npz')
    np.savez(tmp,x=x.numpy(),starts=starts,n=n)
    tmp.replace(CROP)
    atomic(SAVE/'framing.json',c)
    print(CROP,len(starts),flush=True)

if __name__=='__main__':extract()
