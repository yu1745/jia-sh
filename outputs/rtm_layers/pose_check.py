"""Report projected limb-joint error as an independent diagnostic (not a training criterion)."""
from pose_inputs import *
import csv
def run():
    ix=[i for i,c in enumerate(jobs) if c['role']=='test']
    points=[]
    for i in ix:
        c=jobs[i]
        j=np.memmap(W/f"sixh/motion/{c['id']}.bin",'f','r',offset=c['start']*204,shape=(100,17,3))[::4]
        co,si=np.cos(c['theta']),np.sin(c['theta'])
        u=(j-c['delta'])@np.array([[co,0,-si],[0,1,0],[si,0,co]])+[-c['offset'],-c['height'],c['distance']]
        points.append(u[:,:,:2]*[96,-96]/u[:,:,2:]/np.tan(np.deg2rad(c['fov']/2))+[54,96])
    p=np.stack(points)
    rows=[]
    for f in B.glob('*_locations.npy'):
        z=np.load(f,mmap_mode='r')[ix]
        e=np.linalg.norm(z-p,axis=-1)[:,:,5:]
        torso=e[:,:,[0,1,6,7]]
        swapped=0;good=0
        for k in [5,11]:
            a=z[:,:,k:k+2];y=p[:,:,k:k+2]
            mask=np.linalg.norm(y[:,:,0]-y[:,:,1],axis=2)>6
            same=np.linalg.norm(a-y,axis=-1).mean(2)
            alt=np.linalg.norm(a-y[:,:,::-1],axis=-1).mean(2)
            swapped+=((alt<same)&mask).sum();good+=mask.sum()
        rows.append(dict(model=f.stem.split('_')[0],px=e.mean(),torso_px=torso.mean(),over10=100*(e>10).mean(),lr_swap=100*swapped/good))
        print(rows[-1])
    with (L/'projected.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
if __name__=='__main__':run()
