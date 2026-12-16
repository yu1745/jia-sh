"""Optional single-window candidate. RTMPose supplies its usual features and confidence.
ViTPose+ L provides the coordinates. RGB and detector boxes must use the same pixel frame.
"""
from pose_vit import load,crop,refine,torch,B,P,jobs,np
from hard_window import Window as Original

class Window:
    def __init__(self):
        self.base=Original()
        self.vit=load('pl')
        self.mu=torch.tensor([123.675,116.28,103.53],device='cuda')[None,:,None,None]
        self.std=torch.tensor([58.395,57.12,57.375],device='cuda')[None,:,None,None]
    @torch.inference_mode()
    def keypoints(self,rgb,crops):
        im=torch.as_tensor(np.ascontiguousarray(rgb),device='cuda').permute(0,3,1,2).float()
        b=torch.as_tensor(np.ascontiguousarray(crops),device='cuda').float()
        patch=((crop(im,b,256,192,191)-self.mu)/self.std).half()
        out=self.vit(patch,dataset_index=torch.zeros(len(im),dtype=torch.long,device='cuda')).heatmaps
        px,py,_=refine(out)
        return torch.stack([px*(224/47),(py*(255/63)-32)*(224/191)],2).cpu().numpy()
    def __call__(self,rgb,z,crops,scores,grid,width,height,*,fov,bottom=None):
        assert rgb.shape==(25,height if bottom is None else bottom,width,3)
        new=z.astype('f',copy=True)
        new[:,:,:2]=self.keypoints(rgb,crops)
        return self.base(new,crops,scores,grid,width,height,fov=fov,bottom=bottom)
if __name__=='__main__':
    win=Window()
    for i in [i for i,c in enumerate(jobs) if c['role']=='test'][:2]:
        rgb=np.load(P/f'frames/{i}.npy')
        with np.load(P/f'full/{i}.npz') as f:
            args=f['z'],f['crops'],f['score'],f['D'],108,192
        xyz,r,ok=win(rgb,*args,fov=jobs[i]['fov'])
        z=args[0].copy()
        z[:,:,:2]=np.load(B/'pl.npy',mmap_mode='r')[i,:,:,:2]
        x0,r0,_=win.base(z,*args[1:],fov=jobs[i]['fov'])
        assert np.isfinite(xyz).all() and np.allclose(xyz[0],0) and np.allclose(np.linalg.det(r),1,atol=2e-5)
        print(i,'max abs differences vs cached',abs(xyz-x0).max(),abs(r-r0).max(),flush=True)
