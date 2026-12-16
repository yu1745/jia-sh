"""Reproduce the 34-degree reference crop convention with known synthetic FOV."""
import json, time, torch, numpy as np, cv2, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'work/ort12'))
import stress as st
from rtmpose import HERE, W
from dino_backbone import encode

def main():
    out=W/'dino_ab_cuda'
    out.mkdir(exist_ok=True)
    start=time.time()
    if torch.cuda.is_available():
        if hasattr(st.ort,'preload_dlls'):st.ort.preload_dlls()
        opt=st.ort.SessionOptions()
        opt.intra_op_num_threads=2
        opt.log_severity_level=3
        for attr,name in [('det','yolox'),('pose','rtm')]:
            net=st.ort.InferenceSession(str(W/(name+'.onnx')),opt,providers=['CUDAExecutionProvider','CPUExecutionProvider'])
            setattr(st,attr,net)
            print(name,net.get_providers(),flush=True)
    jobs=json.loads((HERE.parent/'distill/full.json').read_text())
    assert len({c['id'] for c in jobs})==65
    for j,c in enumerate(jobs):
        i=c['id']
        path=out/f'{i}.npz'
        if path.exists():continue
        x=np.load(W/f'distill/full/{i}.npy').reshape(60,192,112,4,3).transpose(0,3,1,2,4).reshape(240,192,112,3)
        # Remove the two padding columns on either side before detection.
        images=x[:,:,2:-2,::-1].copy()
        track=[st.extract(im) for im in images]
        found=[n for n,t in enumerate(track) if t is not None]
        assert found, i
        for n,t in enumerate(track):
            if t is not None:continue
            cx,cy,L=track[n-1 if n else found[0]][1]
            mat=np.array([[L/224,0,cx-L/2],[0,L/224,cy-L/2]])
            crop=cv2.warpAffine(images[n],mat,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
            track[n]=(0,[cx,cy,L],st.detect(st.pose,crop),crop[:,:,::-1])
        scores,crops,z,v=map(np.stack,zip(*track))
        feats=np.concatenate([encode(b) for b in np.split(v,15)])
        box=(crops-[54,96,0])/192*(np.tan(np.deg2rad(c['fov']/2))/np.tan(np.deg2rad(17)))+[.5,.5,0]
        np.savez(out/f'{i}.tmp.npz',z=z,v=feats,box=box,scores=scores)
        (out/f'{i}.tmp.npz').replace(path)
        print(j+1,i,len(found),round(time.time()-start,1),flush=True)

if __name__=='__main__':main()
