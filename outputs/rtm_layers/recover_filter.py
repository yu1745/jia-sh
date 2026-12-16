"""Use the development split to select a depth smoothing width, then audit fixed widths."""
from scipy.ndimage import gaussian_filter1d
from recover_eval import dataset,write,np,R,SEEDS
def trial(role,selected=None):
    rows=[];meta,t,_,ep=dataset(role);truth=t[:,:,2].astype(float)
    m=np.array([v['kind'] for v in meta])
    for mode in 'EHI':
        p=ep[None] if mode=='E' else np.stack([np.load(R/f'{mode}{s}_{role}.npy') for s in SEEDS])
        for sigma in ([0,.5,1,1.5,2] if selected is None else [0,selected]):
            z=gaussian_filter1d(p,sigma,axis=2,mode='nearest') if sigma else p
            z=z-z[:,:,:1]
            for name in ('all','full','crop','hard'):
                flag=m==name if name!='all' else np.ones(len(m),bool)
                u=z[:,flag];v=truth[flag]
                d=u[:,:,4:]-u[:,:,:-4];dt=v[:,4:]-v[:,:-4]
                moves=abs(dt)>=.08;quiet=abs(dt)<.02
                mae=abs(u-v).mean()*1000;step=abs(d-dt).mean()*1000
                rows.append(dict(role=role,mode=mode,sigma=sigma,group=name,mae=mae,step=step,score=mae+.6*step,
                                 hits=100*np.mean((d*np.sign(dt))[:,moves]>=.04),false_rate=100*np.mean(abs(d[:,quiet])>=.04)))
    return rows
if __name__=='__main__':
    rows=trial('dev')
    width=min((r for r in rows if r['mode']=='H' and r['group']=='all'),key=lambda r:r['score'])['sigma']
    rows+=trial('test',width)
    write('filter.csv',rows)
