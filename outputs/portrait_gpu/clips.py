from pathlib import Path
import cv2,numpy as np,json
H=Path(__file__).resolve().parent
W=H.parents[1]/'work/portrait_gpu'
jobs=json.loads((H/'jobs.json').read_text())
def frames(c):
    im=cv2.imread(str(W/(str(c['seed'])+'.png')))
    assert im.shape==(2560,1440,3)
    return im.reshape(10,256,10,144,3).transpose(0,2,1,3,4).reshape(100,256,144,3)
if __name__=='__main__':
    bad={}
    for c in jobs:
        x=frames(c)
        edge=np.concatenate((x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]),1)
        change=(np.ptp(edge,axis=0)>6).any(1)
        if change.any():bad[c['seed']]=int(change.sum())
    print('border movement',len(bad),list(bad.items())[:20])
    (W/'bad.json').write_text(json.dumps(bad))
