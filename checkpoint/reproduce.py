"""Private v2 capsule. All writes go under replay/, never into the checkpoint."""
import sys,os,subprocess,json,argparse,hashlib,time,csv
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
R=Path(__file__).resolve().parents[1]
OUT=R/'outputs/semantic_proto'
W=R/'work'
TMP=R/'replay/semantic_proto'
TMP.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(OUT),str(R/'outputs/jepa')]
import torch
from inference import restore,actions,axes,decode,videos,cfg

def core():
    # The original restore constructs unused historical adapters. Load its exact backbone directly.
    from features import backbone
    from safetensors.torch import load_file
    encoder=backbone()
    encoder.blocks[8:].float()
    encoder.norms_block[-1].float()
    encoder.load_state_dict(load_file(str(W/'jepa/model.safetensors')),strict=True)
    tail=torch.load(R/'outputs/jepa/hi/best.pt',map_location='cpu',weights_only=True)['tail']
    missing,extra=encoder.load_state_dict(tail,strict=False)
    assert not extra and len(tail)>0
    return encoder.eval()

def features_rgb(encoder,x):
    assert x.shape==(240,384,224,3) and x.dtype==np.uint8
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    a=((torch.from_numpy(x).cuda().float()/255-mean)/std).permute(0,3,1,2).reshape(12,20,3,384,224).transpose(1,2).contiguous().bfloat16()
    idx=torch.arange(120).reshape(-1,10,6).transpose(1,2).reshape(-1).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=(encoder.patch_embed(a)+encoder.video_mod_embed).reshape(120,336,768)
        z=z.index_select(0,idx).reshape(12,3360,768)
        for blk in encoder.blocks:z=blk(z,T=10,H_patches=24,W_patches=14,mode='video')[0]
        z=encoder.norms_block[-1](z).reshape(120,336,768).index_select(0,idx.argsort())
        return z.reshape(60,2,12,2,7,2,768).mean((1,3,5)).half().reshape(1,60,84,768)

def guard():
    h=hashlib.sha256((OUT/'best.pt').read_bytes()).hexdigest()
    assert h=='3a43bcf3f9faaffa99c6d3eef400d98ce715446346bcda35bab106b5fc9bfe66',h
    assert torch.cuda.is_available()
    print('runtime',torch.__version__,torch.cuda.get_device_name(),h,flush=True)

@torch.inference_mode()
def replay(names):
    net=restore()
    enc=core()
    f=features_rgb(enc,np.load(W/'jepa/fail_81.npy'))
    cached=torch.as_tensor(np.load(W/'jepa/probe/vj81.npy'),device='cuda').view_as(f)
    cosine=torch.nn.functional.cosine_similarity(f.float(),cached.float(),dim=-1).mean().item()
    assert cosine>.995
    q=actions(net(f)[0])
    pred=axes(decode(q,net.mix).cpu().numpy())[0]
    # vj81 = full test row 39
    ref=np.load(OUT/'prediction.npz')['pred'][39]
    smoke=dict(cosine=cosine,axis_mae=abs(pred-ref).mean(0).tolist())
    print('smoke',smoke,flush=True)
    (TMP/'smoke.json').write_text(json.dumps(smoke,indent=2))
    if not names:return
    (TMP/'real').mkdir(exist_ok=True)
    for name,file,n,flt in videos:
        if name not in names:continue
        vf=flt+'scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
        pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(file),'-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
        starts=np.unique(np.r_[np.arange(0,n-239,72),n-240])
        prev=-240;t=time.time()
        x=np.empty((240,384,224,3),np.uint8)
        out=np.zeros((n,15));total=np.zeros((n,1))
        weight=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
        for j,i in enumerate(starts):
            k=i-prev;prev=i
            if k<240:x[:-k]=x[k:]
            x[-k:]=np.frombuffer(pipe.stdout.read(k*x[0].nbytes),np.uint8).reshape(k,384,224,3)
            z=features_rgb(enc,x)
            raw=net(z)[0][0].cpu().numpy()
            total[i:i+240]+=weight
            out[i:i+240]+=raw*weight
            if j%25==0:print(name,j+1,len(starts),round(time.time()-t,1),flush=True)
        assert not pipe.stdout.read(1) and pipe.wait()==0 and total.min()>0
        z=gaussian_filter1d(out/total,1.3,axis=0)
        q=actions(torch.tensor(z,dtype=torch.float32))
        y=axes(decode(q,net.mix.cpu()).numpy())
        assert np.isfinite(y).all()
        dest=TMP/'real'
        np.savetxt(dest/f'{name}.csv',np.c_[np.arange(n),np.arange(n)/30,y,q.numpy()],fmt='%.6f',delimiter=',',
             header=','.join(['frame','seconds','x','y','z','roll','pitch','yaw',*cfg['rules'],'heading_sin','heading_cos']),comments='')
        np.savez(dest/f'{name}.npz',axes=y,strength=q.numpy()[:,:13],raw=z,starts=starts,cos=cosine)
        expected=np.load(OUT/f'real/{name}.npz')
        e=abs(y-expected['axes'])
        result=dict(frames=n,mae=e.mean(0).tolist(),max=e.max(0).tolist(),raw_max=float(abs(z-expected['raw']).max()))
        (dest/(name+'.json')).write_text(json.dumps(result,indent=2))
        print(name,result,flush=True)
        assert result['raw_max']<1e-3, 'Check framework, device, RGB decoder and precision'

def labels():
    from teacher import score,config,seed
    cfg2=config()
    assert cfg==cfg2
    jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
    saved=np.load(W/'semantic_proto/labels.npz')
    out=np.empty_like(saved['labels'])
    for i,c in enumerate(jobs[:1871]):
        k=c['id'];f=c['start'];lo=max(0,f-90)
        j=np.memmap(W/f'sixh/motion/{k}.bin','f','r').reshape(-1,17,3)[lo:f+330]*np.array([1.,1.,-1.])
        r=score(j,cfg,theta=c['theta'])
        sl=slice(f-lo,f-lo+240)
        h=np.radians(r['heading'][sl])
        out[i]=np.column_stack([r['strength'][sl],np.sin(h),np.cos(h),r['axes'][sl]])
    out[1871:]=np.tile(out[1806:1871],(2,1,1))
    # Source VMD -> full rig spot check, protecting the cached training entry point.
    k=jobs[0]['id']
    direct=seed.source(W/f'original_vmd/{k}.vmd')
    bank=seed.source(k)
    e=float(abs(direct-bank).max())
    delta=float(np.max(abs(out-saved['labels'])))
    print('repacked',len(out),'max error',delta,'rig',k,e)
    (TMP/'labels.json').write_text(json.dumps(dict(windows=len(out),max_error=delta,rig=k,rig_error=e)))
    assert e<1e-4 and delta<1e-5

def evaluate(retrained=False):
    import evaluate as ev
    import semantic_net as sn
    dest=TMP/('retrain' if retrained else 'eval')
    dest.mkdir(exist_ok=True)
    if retrained:
        sn.HERE=dest
    else:
        (dest/'history.json').write_bytes((OUT/'history.json').read_bytes())
    ev.HERE=dest
    ev.run()
    x=np.load(OUT/'prediction.npz')['pred']
    y=np.load(dest/'prediction.npz')['pred']
    e=ev.mae(x,y)
    print('replay axis difference',e.mean((0,1)),e.max())
    (dest/'replay.json').write_text(json.dumps(dict(max=float(e.max()),mean=e.mean((0,1)).tolist())))
    if not retrained:assert e.mean((0,1)).max()<.01

def retrain():
    import train
    train.HERE=TMP/'retrain'
    train.HERE.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):train.main()
    evaluate(True)

def render():
    import render as module
    module.H=TMP
    # Preserve the input root for media paths. Rendering writes only into replay/.
    module.W=W
    import shutil
    shutil.copyfile(OUT/'prediction.npz',TMP/'prediction.npz')
    module.synthetic()
    if (TMP/'real').exists():
        for name,file,n,flt in videos:
            if not (TMP/f'real/{name}.npz').exists():continue
            if file.parent==OUT.parent:
                media=TMP.parent/file.name
                if not media.exists():shutil.copyfile(file,media)
        module.real()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['labels','eval','train','smoke','real','render'])
    p.add_argument('--clips',nargs='+',choices=[c[0] for c in videos],default=[c[0] for c in videos])
    a=p.parse_args()
    guard()
    if a.task=='labels':labels()
    if a.task=='eval':evaluate()
    if a.task=='smoke':replay([])
    if a.task=='real':replay(a.clips)
    if a.task=='train':retrain()
    if a.task=='render':render()
