import subprocess
from inference import *
from orient_rgb import features_rgb
from test_high import restore as load_core
from scipy.ndimage import gaussian_filter1d

@torch.inference_mode()
def run():
    core,_,_=load_core()
    net=restore()
    test=np.load(W/'jepa/fail_81.npy')
    xx=features_rgb(core,test).float()
    ref=torch.as_tensor(np.load(U/'vj81.npy'),device='cuda').view_as(xx).float()
    cos=F.cosine_similarity(xx,ref,dim=-1).mean().item()
    assert cos>.995
    print('cache reproduction cosine',cos,flush=True)
    for name,file,n,flt in videos:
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
            z=features_rgb(core,x)
            raw=net(z)[0][0].cpu().numpy()
            total[i:i+240]+=weight
            out[i:i+240]+=raw*weight
            if j%25==0:print(name,j+1,len(starts),round(time.time()-t,1),flush=True)
        assert not pipe.stdout.read(1) and pipe.wait()==0 and total.min()>0
        z=gaussian_filter1d(out/total,1.3,axis=0)
        q=actions(torch.tensor(z,dtype=torch.float32))
        y=axes(decode(q,net.mix.cpu()).numpy())
        assert np.isfinite(y).all()
        dest=HERE/'real';dest.mkdir(exist_ok=True)
        np.savetxt(dest/f'{name}.csv',np.c_[np.arange(n),np.arange(n)/30,y,q.numpy()],fmt='%.6f',delimiter=',',
             header=','.join(['frame','seconds','x','y','z','roll','pitch','yaw',*cfg['rules'],'heading_sin','heading_cos']),comments='')
        np.savez(dest/f'{name}.npz',axes=y,strength=q.numpy()[:,:13],raw=z,starts=starts,cos=cos)
        print(name,'peak yaw speed',np.max(abs(np.diff(y[:,5]))),'range',np.round(np.ptp(y,axis=0),2),flush=True)
if __name__=='__main__':run()
