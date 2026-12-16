"""Run frozen semantic-v2 on local video. Optional screen-space arm columns never feed the six axes."""
import argparse,subprocess,sys,math
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'checkpoint'))
import reproduce as v2

def stream(video,framing):
    # The named regression modes expect the corresponding frozen 30 Hz source.
    if framing=='fit':
        vf=('fps=30,scale=216:384:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=area,'
            'pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080')
    elif framing=='center':
        vf=('fps=30,scale=216:384:force_original_aspect_ratio=increase:flags=area,crop=216:384,'
            'pad=224:384:4:0:color=0x808080')
    else:
        vf=next(flt for name,_,_,flt in v2.videos if name==framing)+'scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
    cmd=['ffmpeg','-nostdin','-loglevel','error','-i',str(video),'-map','0:v:0','-an','-vf',vf,'-fps_mode','passthrough',
         '-pix_fmt','rgb24','-f','rawvideo','-']
    buf=np.empty((240,384,224,3),np.uint8)
    size=buf[0].nbytes
    total=0
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as pipe:
        try:
            while True:
                n=240 if not total else 72
                block=pipe.stdout.read(n*size)
                if len(block)%size:raise IOError('Truncated raw RGB frame')
                k=len(block)//size
                if k:
                    x=np.frombuffer(block,np.uint8).reshape(k,384,224,3)
                    if total:
                        buf[:-k]=buf[k:]
                        buf[-k:]=x
                    else:
                        buf[:k]=x
                        if k<240:buf[k:]=x[-1]
                    total+=k
                    yield max(0,total-240),total,buf
                if k<n:break
            if pipe.wait():raise IOError('Video decode failed')
            if not total:raise ValueError('No video frames')
        finally:
            if pipe.poll() is None:pipe.terminate()

@torch.inference_mode()
def infer(video,framing,extra):
    v2.guard()
    m=v2.restore()
    enc=v2.core()
    predict=None
    if extra:
        from pca_rgb import compress
        from probe import loadprobe
        p=torch.load(H/'pca.pt',weights_only=True)
        mu=p['mean'].cuda();proj=p['projection'].cuda()
        nets=[loadprobe(f'arms_pca_paired_{seed}',1312) for seed in [125,515,918]]
        def predict(z):
            precision=torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision('high')
                x=torch.tensor(compress(z,mu,proj),device='cuda')
            finally:
                torch.set_float32_matmul_precision(precision)
            return torch.stack([model(x)[0,:,12:14] for model in nets]).mean(0)
    chunks=[]
    for start,n,x in stream(video,framing):
        z=v2.features_rgb(enc,x)
        raw=m(z)[0][0]
        if predict is not None:raw=torch.cat([raw,predict(z)],-1)
        chunks.append((start,raw.cpu().numpy()))
        if len(chunks)%25==1:print(n,'frames',flush=True)
    total=np.zeros((n,1));raw=np.zeros((n,chunks[0][1].shape[-1]))
    weight=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
    for i,chunk in chunks:
        end=min(n,i+240)
        total[i:end]+=weight[:end-i]
        raw[i:end]+=chunk[:end-i]*weight[:end-i]
    assert total.min()>0
    raw=gaussian_filter1d(raw/total,1.3,axis=0)
    a=v2.actions(torch.tensor(raw[:,:15],dtype=torch.float32))
    y=v2.axes(v2.decode(a,m.mix.cpu()).numpy())
    out=np.c_[np.arange(n),np.arange(n)/30,y,a.numpy(),np.linalg.norm(raw[:,13:15],axis=1)]
    columns=['frame','seconds','x','y','z','roll','pitch','yaw',*v2.cfg['rules'],'heading_sin','heading_cos','heading_norm']
    if extra:
        out=np.c_[out,raw[:,15:].clip(-1,1)]
        columns+=['screen_arm_right','screen_arm_up']
    if not np.isfinite(out).all():raise ValueError('Non-finite model output')
    return out,columns
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('video',type=Path)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--framing',choices=['fit','center',*[c[0] for c in v2.videos]],default='fit')
    parser.add_argument('--arms',action='store_true')
    a=parser.parse_args()
    if not a.video.is_file():parser.error('Local video not found')
    if a.csv.exists() or a.csv.suffix.lower()!='.csv':parser.error('Choose an unused .csv output path')
    out,columns=infer(a.video.resolve(),a.framing,a.arms)
    a.csv.parent.mkdir(exist_ok=True,parents=True)
    with a.csv.open('x',encoding='utf-8',newline='') as f:
        np.savetxt(f,out,fmt='%.6f',header=','.join(columns),delimiter=',',comments='')
    print('saved',len(out),a.csv)
if __name__=='__main__':main()
