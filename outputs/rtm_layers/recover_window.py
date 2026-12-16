"""Inference for an RTMPose window. Uses E203 for lateral and height, H941 for depth and K941 for rotation."""
from recover_cache import model,coords,project,torch,np
from recover_train import Head,R,ortho

class Window:
    def __init__(self):
        self.encoder=model('E',203)
        self.heads={}
        for m in 'HK':
            net=Head(m)
            net.load_state_dict(torch.load(R/f'{m}941.pt',map_location='cpu',weights_only=True))
            self.heads[m]=net.eval().cuda()

    @torch.inference_mode()
    def __call__(self,z,crops,scores,grid,width,height,*,fov=34.,bottom=None,smooth=False):
        """25 samples at 7.5 Hz. Input dimensions describe the full sensor before any bottom cut.
        Returns camera-relative XYZ in metres, rotation matrices and a detection-validity mask.
        """
        assert z.shape==(25,17,3) and crops.shape==(25,3) and scores.shape==(25,)
        assert grid.shape==(25,768,8,6)
        x,sc=coords(z,crops,scores,fov,width,height,height if bottom is None else bottom)
        inputs=[torch.from_numpy(np.ascontiguousarray(a))[None].cuda() for a in (x,z.astype('f'),grid.astype('e'),sc)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            latent=project(self.encoder,*inputs)
            depth=self.heads['H'](latent)
            rot=self.heads['K'](latent)
        xyz=latent[0,:,:3].cpu().numpy().copy()
        xyz[:,2]=depth[0].cpu().numpy()
        if smooth:
            from scipy.ndimage import gaussian_filter1d
            zf=gaussian_filter1d(xyz[:,2],1,mode='nearest')
            xyz[:,2]=zf-zf[0]
        return xyz,ortho(rot)[0].cpu().numpy(),scores>.3

if __name__=='__main__':
    from recover_cache import P,JOBS
    win=Window()
    for folder in ('full','crop','lower'):
        i=next(i for i,c in enumerate(JOBS) if c['role']=='test')
        with np.load(P/f'{folder}/{i}.npz') as f:
            bottom=192 if folder=='full' else int(f['height']) if folder=='lower' else (117,132,147)[(i//5)%3]
            xyz,r,ok=win(f['z'],f['crops'],f['score'],f['D'],108,192,fov=JOBS[i]['fov'],bottom=bottom)
            assert np.isfinite(xyz).all() and np.allclose(xyz[0],0) and np.allclose(np.linalg.det(r),1,atol=1e-4)
            print(folder,xyz.shape,r.shape,int(ok.sum()))
