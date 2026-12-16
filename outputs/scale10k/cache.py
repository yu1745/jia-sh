from pathlib import Path
import cv2,numpy as np,time,json,os
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent
P=H.parents[1]/'work/scale10k'
def read(c):
    f=P/f"{c['seed']}.png"
    for _ in range(3600):
        if f.exists():break
        if (P/'ready.json').exists():return None
        time.sleep(.25)
    im=cv2.imread(str(f))
    if im is None:raise RuntimeError('missing render '+str(f))
    x=im.reshape(10,256,10,144,3).transpose(0,2,1,3,4).reshape(100,256,144,3)
    edge=np.concatenate((x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]),1)
    if (np.ptp(edge,axis=0)>6).any():return None
    return x[:,:,:,::-1].copy()
def atomic(f,obj):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj));os.replace(tmp,f)
def main():
    import torch
    cv2.setNumThreads(1)
    jobs=json.loads((P/'plan.json').read_text())
    rigs={k:np.memmap(P/f'{k}.bin','f',mode='r').reshape(-1,17,3) for k in set(c['id'] for c in jobs)}
    completed=[];index=0
    for i in range(100):
        f=P/f's{i:03}.json'
        if not f.exists():break
        meta=json.loads(f.read_text());completed+=meta['jobs'];index=meta['cursor']
    i=len(completed)//100
    with ThreadPoolExecutor(4) as pool:
        while i<100:
            out=np.lib.format.open_memmap(P/'staging.npy',mode='w+',dtype='uint8',shape=(100,25,192,112,12))
            group=[]
            while len(group)<100:
                work=jobs[index:index+min(12,100-len(group))]
                if not work:raise RuntimeError('need additional jobs')
                for c,rgb in zip(work,pool.map(read,work)):
                    index+=1
                    if rgb is None:continue
                    a=torch.from_numpy(rgb).cuda().permute(0,3,1,2)
                    a=torch.nn.functional.pad(torch.nn.functional.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
                    out[len(group)]=a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape(25,192,112,12).round().byte().cpu().numpy()
                    group.append(c)
            out.flush();del out
            os.replace(P/'staging.npy',P/f's{i:03}.npy')
            atomic(P/f's{i:03}.json',dict(cursor=index,jobs=group))
            completed+=group;i+=1
            status=dict(windows=len(completed),rendered=index,sources=len(set(c['id'] for c in completed)),distinct_starts=len(set((c['id'],c['start']) for c in completed)))
            print(status,flush=True)
            atomic(H/'cache_status.json',status)
    atomic(P/'ready.json',dict(count=len(completed)))
    atomic(H/'manifest.json',completed)
if __name__=='__main__':main()
