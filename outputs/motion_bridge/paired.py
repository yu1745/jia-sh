"""One fixed crop and RTMPose on real EMOKINE video. Never use any Bilibili clip."""
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort,zipfile,sys
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parents[2]/'work/motion_bridge'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from rtmpose import detect
cv2.setNumThreads(1)
for name in ['video','images','keypoints','clips']:(P/name).mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(P/'verified.zip')
for p in z.namelist():
    if '/FLD/' in p and p.endswith('mp4'):
        f=P/'video'/Path(p).name
        if not f.exists():f.write_bytes(z.read(p))
opt=ort.SessionOptions();opt.intra_op_num_threads=1
pose=ort.InferenceSession(str(P.parent/'rtm.onnx'),opt,providers=['CPUExecutionProvider'])
def run(f):
    k=f.stem[4:];dest=P/f'keypoints/{k}.npy'
    if dest.exists():return
    cap=cv2.VideoCapture(str(f));cap.set(cv2.CAP_PROP_BUFFERSIZE,2)
    assert cap.get(5)==25 and cap.get(3)==1920 and cap.get(4)==1080
    data=[];kp=[]
    while True:
        ok,img=cap.read()
        if not ok:break
        x=cv2.resize(img[:,645:1275],(224,384),interpolation=cv2.INTER_AREA)
        data.append(x[:,:,::-1])
        kp.append(detect(pose,x)[5:])
    cap.release()
    np.save(P/f'images/{k}.npy',np.stack(data))
    np.save(dest,np.float32(kp))
    print(k,len(data),round(np.mean(np.stack(kp)[:,:,2]),3),flush=True)
files=sorted((P/'video').glob('*.mp4'))
assert len(files)==63
with ThreadPoolExecutor(5) as pool:list(pool.map(run,files))
