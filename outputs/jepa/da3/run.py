"""Run from project root with torch_cuda and local deps in work/jepa/da3/deps."""
from pathlib import Path
import numpy as np,json,sys,cv2,subprocess,time
J=Path('outputs/jepa')
A=J/'da3'
W=Path('work/jepa/da3')
sys.path[:0]=[str(W/'deps'),str(W/'src/src'),'outputs/training']
cfg=json.loads(Path('outputs/distill/full.json').read_text())
clips={p.stem:s for p,s in zip(sorted(Path('outputs').glob('BV1Fy*.mp4')),[8,52])}
keys=list(clips)+[10196,10303,10366,10437]
keys+= [c['id'] for c in cfg if c['id'] not in keys]
def rgb(i):
    if i in clips:
        raw=subprocess.check_output(['ffmpeg','-loglevel','error','-ss',str(clips[i]),'-i',f'outputs/{i}.mp4','-frames:v','240','-vf','scale=216:384:flags=area','-pix_fmt','rgb24','-f','rawvideo','-'])
        return np.frombuffer(raw,'u1').reshape(240,384,216,3)
    x=np.load(f'work/distill/full/{i}.npy').reshape(60,192,112,4,3).transpose(0,3,1,2,4).reshape(240,192,112,3)
    return x[:,:,2:-2].copy()
def pose():
    import rtmpose
    ort=rtmpose.session()
    for i in keys:
        dest=W/f'{i}_pose.npy'
        if dest.exists():continue
        t=time.time()
        y=np.stack([rtmpose.detect(ort,img[:,:,::-1]) for img in rgb(i)])
        np.save(dest,y)
        print(i,round(time.time()-t,2),np.percentile(y[:,11:13,2],(5,50)))
def depth():
    import torch,hashlib
    from safetensors.torch import load_file
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    torch.set_num_threads(4)
    model=create_object(OmegaConf.load(W/'config.json').config)
    state=load_file(W/'model.safetensors')
    model.load_state_dict({k.removeprefix('model.'):v for k,v in state.items()},strict=True)
    print(torch.__version__,torch.cuda.get_device_name(),sum(p.numel() for p in model.parameters()))
    model.eval().cuda()
    from depth_anything_3.utils.io.input_processor import InputProcessor
    pre=InputProcessor()
    h=378
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    b=8
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in keys:
            dest=W/f'{i}_depth.npy'
            if dest.exists():continue
            imgs=rgb(i)
            f=np.stack([np.asarray(pre._make_divisible_by_resize(pre._resize_longest_side(pre._load_image(frame),h),14)) for frame in imgs])
            x=((torch.from_numpy(f).cuda().float()/255-mean)/std).permute(0,3,1,2).contiguous()
            assert np.allclose(x[0].cpu().numpy(),pre._normalize_image(pre._load_image(f[0])).numpy(),atol=1e-5)
            if i==keys[0]:
                a=model(x[None,:1]).depth
                c=model(x[None,:b]).depth
                print(a.shape,c.shape,'single-batch',float((a-c[:,:1]).abs().mean()))
            torch.cuda.synchronize()
            t=time.perf_counter()
            d=torch.cat([model(x[None,k:k+b]).depth[0] for k in range(0,len(x),b)]).float().cpu().numpy()
            sec=time.perf_counter()-t
            print(i,d.shape,round(sec,3),round(240/sec,1),torch.cuda.max_memory_allocated()//2**20,torch.cuda.max_memory_reserved()//2**20,np.nanpercentile(d,[5,50,95]))
            assert d.shape==(240,378,210) and np.isfinite(d).all()
            np.save(dest,d)
if __name__=='__main__':
    globals()[sys.argv[1]]()
