import detector_tcn as dt
from rtm_eval import *
def models():
    m=dt.DetectorTCN()
    m.load_state_dict(torch.load(H/'detector_native.pt',map_location='cpu',weights_only=True)['model'])
    return load_net(),m.eval(),dt.load_model(),np.load(H/'align.npz')
def combine(nets,z,box):
    old,a,b,weights=nets
    uv,_=adapt(z,box,[weights['full'],weights['upper']],'aligned')
    p0,r0=predict(old,uv)
    p1,r1=dt.infer(a,z,box);p2,r2=dt.infer(b,z,box)
    # Median suppresses a single model's outlying depth. For image plane motion use the refitted models.
    p=(p1+p2)*.5
    p[:,2]=np.median(np.stack([p0[:,2],p1[:,2],p2[:,2]]),0)
    # Nearest proper rotation to a weighted sum.
    U,_,V=np.linalg.svd(.5*r0+.25*r1+.25*r2)
    U[:,:,2]*=np.linalg.det(U@V)[:,None]
    return p,U@V
if __name__=='__main__':
    nets=models()
    for k,(u,z,v,f) in fetch().items():
        xyz,R=combine(nets,z,u[:,34:])
        a,b,d,e=score(k,f,xyz,R)
        print(k,d.mean(),e.mean())
    old=np.load(H.parent/'rtm_video.npz')
    xyz,R=combine(nets,old['points'],old['box'])
    a,b,d,e=score(12,np.arange(1720,1900),xyz,R)
    print('full',d.mean(),e.mean())
