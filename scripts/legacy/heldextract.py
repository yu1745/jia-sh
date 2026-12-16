import sys,json,base64,subprocess,time
sys.path.insert(0,'../outputs/training')
from rtmpose import detect,session,cv2,np
from dino_backbone import encode
from pathlib import Path
ss=session()
proc=subprocess.Popen(['node','held.cjs',*sys.argv[1:]],stdout=subprocess.PIPE)
folder=Path('held');folder.mkdir(exist_ok=True)
start=time.time()
for line in proc.stdout:
    k,j,v,theta,distance,wear,chunk=json.loads(line)
    f,gt,imgs=zip(*chunk)
    imgs=[cv2.imdecode(np.frombuffer(base64.b64decode(im),np.uint8),1) for im in imgs]
    z=np.stack([detect(ss,im) for im in imgs])
    rgb=np.stack(imgs)[:,:,:,::-1].copy()
    feat=np.concatenate([encode(rgb[t:t+8]) for t in range(0,len(rgb),8)])
    np.savez(folder/f'{k}_{j}_{v}.npz',frames=f,xy=gt,z=z,theta=theta,distance=distance,wear=wear,features=feat)
    if j==0 or k==11:cv2.imwrite(str(folder/f'{k}_{j}_{v}.jpg'),imgs[10])
    if v:print(k,round(time.time()-start),flush=True)
assert proc.wait()==0
