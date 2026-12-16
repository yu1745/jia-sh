"""Run selected depth and XY/orientation heads on one RTMPose window, without the VMD rig."""
from knee_train import A,B,P,restore,SEEDS,ortho,np,json,torch,jobs,cuts
from recover_cache import model,coords,project

class Window:
    def __init__(self,ensemble=False):
        self.encoder=model('E',203)
        sel=json.loads((A/'selection.json').read_text())
        assert sel['xy']==sel['rotation']=='O'
        seed_o=min(SEEDS,key=lambda s:json.loads((A/f'O{s}.json').read_text())['best'])
        self.depth=[restore(sel['mode'],s) for s in (SEEDS if ensemble else [sel['seed']])]
        self.pose=[restore('O',s) for s in (SEEDS if ensemble else [seed_o])]

    @torch.inference_mode()
    def __call__(self,z,crops,scores,grid,width,height,*,fov,bottom=None):
        """25 observations at 7.5 Hz. Return relative XYZ in metres, rotation matrices, detection mask.
        Supply vertical FOV in degrees and original sensor dimensions. bottom is the retained height.
        """
        assert z.shape==(25,17,3) and crops.shape==(25,3) and scores.shape==(25,)
        assert grid.shape==(25,768,8,6)
        x,sc=coords(z,crops,scores,fov,width,height,height if bottom is None else bottom)
        args=[torch.from_numpy(np.ascontiguousarray(a))[None].cuda() for a in (x,z.astype('f'),grid.astype('e'),sc)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            latent=project(self.encoder,*args)
            depth=torch.stack([net(latent) for net in self.depth]).mean(0)
            pose=torch.stack([net(latent) for net in self.pose]).mean(0)
        xyz=torch.cat([pose[0,:,:2],depth[0,:,None]],-1)
        return xyz.cpu().numpy(),ortho(pose[0,:,2:]).cpu().numpy(),scores>.3

if __name__=='__main__':
    i=next(v['i'] for v in cuts() if v['role']=='test')
    j=next(v['i'] for v in json.loads((A/'windows.json').read_text()) if v['role']=='test' and v['min_hip']<.55)
    for multi in [False,True]:
        win=Window(multi)
        for folder,k in [(P/'full',i),(B,i),(P/'full',j)]:
            with np.load(folder/f'{k}.npz') as f:
                h=int(f['height']) if 'height' in f else 192
                xyz,rot,ok=win(f['z'],f['crops'],f['score'],f['D'],108,192,fov=jobs[k]['fov'],bottom=h)
            assert np.isfinite(xyz).all() and xyz.shape==(25,3) and np.allclose(xyz[0],0)
            assert np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=2e-5) and np.allclose(np.linalg.det(rot),1,atol=2e-5)
            print('ensemble',multi,'index',k,'height',h,'valid',ok.sum())
