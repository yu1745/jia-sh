from pathlib import Path
import cv2,numpy as np,json,time,torch
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
P=H.parents[1]/'work/token_scale'
def read(c):
    f=P/f"{c['seed']}.png"
    for _ in range(120):
        if f.exists():break
        time.sleep(1)
    x=cv2.imread(str(f)).reshape(10,256,10,144,3).transpose(0,2,1,3,4).reshape(100,256,144,3)
    edge=np.concatenate((x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]),1)
    if (np.ptp(edge,axis=0)>6).any():return None
    return x[:,:,:,::-1].copy()
if __name__=='__main__':
    cv2.setNumThreads(1)
    jobs=json.loads((P/'candidate.json').read_text())
    out=np.lib.format.open_memmap(P/'rgb.npy',mode='w+',dtype='uint8',shape=(len(jobs),25,192,112,12))
    ok=[]
    with ThreadPoolExecutor(4) as pool:
        for c,rgb in zip(jobs,pool.map(read,jobs)):
            if rgb is None:continue
            a=torch.from_numpy(rgb).cuda().permute(0,3,1,2)
            a=torch.nn.functional.pad(torch.nn.functional.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
            out[len(ok)]=a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape(25,192,112,12).round().byte().cpu().numpy()
            ok.append(c)
    out.flush()
    (H/'jobs.json').write_text(json.dumps(ok,indent=1))
    print(len(ok),len(set(c['id'] for c in ok)))
