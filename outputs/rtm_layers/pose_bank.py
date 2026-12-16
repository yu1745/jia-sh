"""Cache comparable geometric signals; all encoders use the exact same YOLOX boxes."""
from pose_inputs import *
from recover_cache import coords
from scipy.ndimage import gaussian_filter1d
MODELS=['rtm','vb','pb','intel','yolo','pl']
def prepare(name):
    ref=np.load(B/'rtm.npz')
    z=ref['z'] if name=='rtm' else np.load(B/f'{name}.npy')
    b=ref['box'];ss=ref['score'];assert len(z)==len(jobs)
    g=[];projected=[]
    for i,c in enumerate(jobs):
        x,s=coords(z[i],b[i],ss[i],c['fov'])
        ratios=s[:,:18].clip(.004,1.2)
        lg=np.log(ratios);rels=(lg-np.median(lg,axis=0)).clip(-.65,.65)
        delta=(s[:,:18]-np.median(s[:,:18],axis=0))*36
        g.append(np.c_[x,s[:,:18]*4,s[:,18:],rels*6,delta.clip(-4,4)])
        u=(z[i,:,:,:2]-112)*b[i,:,None,2:]/224+b[i,:,None,:2]
        projected.append(u)
    g=np.array(g,dtype='f')
    tr=np.array([r['role']=='train' for r in jobs])
    # Confidence scale differs between heatmap, YOLO and SimCC decoders.
    conf=g[:,:,82:99];mu=conf[tr].mean((0,1));sd=conf[tr].std((0,1)).clip(.02)
    g[:,:,82:99]=((conf-mu)/sd).clip(-5,5)
    np.savez(B/f'{name}_norm.npz',mu=mu,sd=sd)
    out=np.concatenate([g,z[:,:,:,:2].reshape(len(z),25,34)/224],-1)
    assert np.isfinite(out).all() and g.shape[-1]==209
    np.save(B/f'{name}_locations.npy',np.array(projected,dtype='f'))
    np.save(B/f'{name}_tmp.npy',out)
    os.replace(B/f'{name}_tmp.npy',B/f'{name}_inputs.npy')
    print(name,out.shape,np.mean(z[:,:,:,2]),flush=True)
if __name__=='__main__':
    end=time.time()+1800
    while time.time()<end:
        todo=[m for m in MODELS if not (B/f'{m}_inputs.npy').exists()]
        if not todo:break
        for m in todo:
            if (B/f'{m}_grid.npy').exists():prepare(m)
        time.sleep(2)
