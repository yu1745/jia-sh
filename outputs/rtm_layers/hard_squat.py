"""Additional stricter, low and symmetric squat diagnostic. Never used as a model input."""
from pathlib import Path
import json,numpy as np
L=Path(__file__).resolve().parent/'hard'
B=L.parents[2]/'work/rtm_layers/hard'
if __name__=='__main__':
    p=json.loads((L/'plan.json').read_text())
    g=np.load(B/'grounded.npy')
    for i,c in enumerate(p):
        if not g[i].any():continue
        path=B.parents[1]/f"sixh/motion/{c['id']}.bin"
        j=np.memmap(path,'f','r',offset=c['start']*204,shape=(100,17,3))[::4]
        a=j[:,15:17,1];k=j[:,13:15,1]
        g[i]&=(j[:,11:13,1].mean(1)<.58)&(np.ptp(a,axis=1)<.06)&(np.ptp(k,axis=1)<.12)&(k.min(1)>.31)
    np.save(B/'deep_squat.npy',g)
