"""Combined inference using the three independently validation-selected weights."""
from knee_window import model,coords,project,cuts,P,B,jobs
from large_train import L,read_weights,SEEDS,json,torch,np
from knee_train import restore,ortho
class Window:
    def __init__(self,ensemble=False):
        cfg=json.loads((L/'selection.json').read_text())
        self.encoder=model('E',203)
        self.nets={};self.heads={}
        for field,abbrev,old in [('depth','dseed','S'),('orientation','rseed','O'),('xy','xyseed','O')]:
            m=cfg[field]
            names=[]
            for s in SEEDS if ensemble else [cfg[abbrev]]:
                key=(old if m=='small' else m,s,m=='small')
                if key not in self.nets:self.nets[key]=restore(old,s) if m=='small' else read_weights(m,s)
                names.append(key)
            self.heads[field]=names

    @torch.inference_mode()
    def __call__(self,z,crops,scores,grid,width,height,*,fov,bottom=None):
        """As in knee_window. Returns XYZ in metres relative to frame zero, 3D rotations and valid detections."""
        assert z.shape==(25,17,3) and grid.shape==(25,768,8,6)
        x,sc=coords(z,crops,scores,fov,width,height,height if bottom is None else bottom)
        args=[torch.from_numpy(np.ascontiguousarray(a))[None].cuda() for a in (x,z.astype('f'),grid.astype('e'),sc)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=project(self.encoder,*args)
            y={k:net(raw) for k,net in self.nets.items()}
        def average(field):return torch.stack([y[k] for k in self.heads[field]]).mean(0)[0]
        xyz=torch.cat([average('xy')[:,:2],average('depth')[:,None]],-1)
        return xyz.cpu().numpy(),ortho(average('orientation')[:,-6:]).cpu().numpy(),scores>.3

if __name__=='__main__':
    i=next(v['i'] for v in cuts() if v['role']=='test')
    j=next(k for k,c in enumerate(jobs) if c['role']=='test' and c['kind']=='bend_side')
    for avg in [False,True]:
        win=Window(avg)
        for folder,k in [(P/'full',i),(B,i),(P/'full',j)]:
            with np.load(folder/f'{k}.npz') as f:
                h=int(f['height']) if 'height' in f else 192
                xyz,rot,ok=win(f['z'],f['crops'],f['score'],f['D'],108,192,fov=jobs[k]['fov'],bottom=h)
            assert np.isfinite(xyz).all() and xyz.shape==(25,3) and np.allclose(xyz[0],0)
            assert np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=2e-5) and np.allclose(np.linalg.det(rot),1,atol=2e-5)
            print('ensemble',avg,'index',k,'height',h,'valid',ok.sum())
