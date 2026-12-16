"""One immutable V2 RGB encoder pass, shared by both heads. No labels."""
import sys, subprocess
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'checkpoint'))
import reproduce as v2
import torch
cache=root/'work/semantic_v3'
cache.mkdir(exist_ok=True)
@torch.inference_mode()
def run():
    v2.guard()
    enc=v2.core()
    for name,file,n,flt in v2.videos:
        dest=cache/(name+'.npy')
        if dest.exists():continue
        vf=flt+'scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
        starts=np.unique(np.r_[np.arange(0,n-239,72),n-240])
        prev=-240
        x=np.empty((240,384,224,3),np.uint8)
        out=[]
        with subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(file),'-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE) as pipe:
            for i in starts:
                k=i-prev;prev=i
                if k<240:x[:-k]=x[k:]
                x[-k:]=np.frombuffer(pipe.stdout.read(k*x[0].nbytes),np.uint8).reshape(k,384,224,3)
                out.append(v2.features_rgb(enc,x).cpu().numpy())
            assert not pipe.stdout.read(1) and pipe.wait()==0
        np.save(cache/'tmp.npy',np.concatenate(out))
        (cache/'tmp.npy').replace(dest)
        print(name,len(out))
    data=np.load(root/'work/motion_bridge/emokine.npz')
    files=sorted((root/'work/motion_bridge/clips').glob('*.npy'))
    assert np.array_equal(data['keys'],[f.stem for f in files])
    np.save(cache/'paired.npy',np.concatenate([v2.features_rgb(enc,np.load(f)).cpu().numpy() for f in files]))
    print('paired',len(files))
if __name__=='__main__':run()
