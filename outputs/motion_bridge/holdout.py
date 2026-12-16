"""Only after fitting. Cache held-out v2 grid activations and verify against frozen raw predictions."""
from cache_rgb import *
from pca_rgb import compress
import subprocess
from scipy.ndimage import gaussian_filter1d
@torch.inference_mode()
def run():
    pca='pca' in sys.argv
    if pca:
        stats=torch.load(HERE/'pca.pt',weights_only=True)
        mu=stats['mean'].cuda();proj=stats['projection'].cuda()
        torch.set_float32_matmul_precision('high')
    model=v2.restore()
    enc=v2.core()
    for name,file,n,flt in v2.videos:
        vf=flt+'scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
        pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(file),'-vf',vf,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
        ref=np.load(HERE.parent/f'semantic_proto/real/{name}.npz')
        starts=ref['starts']
        prev=-240
        x=np.empty((240,384,224,3),np.uint8)
        out=np.zeros((n,15));total=np.zeros((n,1))
        weight=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
        allf=[]
        for i in starts:
            k=i-prev;prev=i
            if k<240:x[:-k]=x[k:]
            x[-k:]=np.frombuffer(pipe.stdout.read(k*x[0].nbytes),np.uint8).reshape(k,384,224,3)
            z=v2.features_rgb(enc,x)
            allf.append(compress(z,mu,proj) if pca else extract(model,z))
            total[i:i+240]+=weight
            out[i:i+240]+=model(z)[0][0].cpu().numpy()*weight
        assert not pipe.stdout.read(1) and pipe.wait()==0 and total.min()>0
        z=gaussian_filter1d(out/total,1.3,axis=0)
        e=np.max(abs(z-ref['raw']))
        print(name,len(allf),e,flush=True)
        assert e<.001
        np.savez(P/('pca_'*int(pca)+f'hold_{name}.npz'),rgb=np.concatenate(allf),starts=starts)
if __name__=='__main__':run()
