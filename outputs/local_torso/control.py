"""Input ablation. Same model, target, training, 15 Hz, 112-square letterbox. No pose detector."""
import evaluate as ev,train as tr
from windows import *
from features_local import encode,reproduce
def full(x):
    return np.stack([cv2.copyMakeBorder(cv2.resize(frame,(63,112),interpolation=cv2.INTER_AREA),0,0,24,25,cv2.BORDER_CONSTANT,value=(127,127,127)) for frame in x[::2]])
def cache():
    core=reproduce.core();t=time.time()
    batch=5
    for name in real:
        ref=np.load(O/f'semantic_v4/real/{name}.npz')
        raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(O/f'motion_review/assets/{name}.mp4'),'-vf','scale=216:384:flags=area','-an','-pix_fmt','rgb24','-f','rawvideo','-'])
        frames=full(np.frombuffer(raw,'u1').reshape(len(ref['strength']),384,216,3))
        del raw
        a=np.stack([frames[i//2:i//2+120] for i in ref['starts']])
        y=np.concatenate([encode(core,a[j:j+batch]) for j in range(0,len(a),batch)])
        print(name,time.time()-t);np.save(dest/f'{name}.npy',y)
    out=np.lib.format.open_memmap(dest/'features.npy',mode='w+',dtype='float16',shape=(len(rows),60,9,768))
    with ThreadPoolExecutor(5) as pool:
        for j in range(0,len(rows),batch):
            group=rows[j:j+batch]
            x=np.stack(list(pool.map(lambda i:full(rgb(i)),group)))
            out[j:j+len(group)]=encode(core,x)
            if j%200==0:print(j,time.time()-t)
    out.flush();np.save(dest/'order.npy',rows)
if __name__=='__main__':
    dest=P/'full';dest.mkdir(exist_ok=True)
    if not (dest/'order.npy').exists():cache()
    ev.P=tr.P=dest;ev.H=tr.H=H/'full';ev.H.mkdir(exist_ok=True)
    tr.torch.cuda.empty_cache()
    if '--eval' not in sys.argv:tr.train()
    net=tr.Local()
    net.load_state_dict(tr.torch.load(ev.H/'best.pt',map_location='cpu',weights_only=True))
    ev.assess(net.cuda())
