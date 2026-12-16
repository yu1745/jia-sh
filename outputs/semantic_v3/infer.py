"""Shared cache, same window starts, taper and temporal smoothing as V2."""
from network import *
from scipy.ndimage import gaussian_filter1d
from inference import actions as old_actions
from scorer import cfg
out=HERE/'real'
out.mkdir(exist_ok=True)
def forward(net,x):
    return torch.cat([net(z.cuda())[0] for z in x.split(12)]).cpu()
def combine(x,n,starts):
    assert len(x)==len(starts) and starts[0]==0 and starts[-1]+240==n
    w=(np.sin((np.arange(240)+.5)*np.pi/240)**2+.002)[:,None]
    p=np.zeros((n,x.shape[2]))
    total=np.zeros((n,1))
    for k,i in enumerate(starts):
        p[i:i+240]+=x[k]*w
        total[i:i+240]+=w
    assert total.min()>0
    return gaussian_filter1d(p/total,1.3,axis=0)
@torch.inference_mode()
def run():
    model=restore()
    frozen=v2.restore()
    history=json.loads((HERE/'history.json').read_text())
    assert history[-1]['step']==2500
    print('selected',min(history,key=lambda r:r['dev'][-1])['step'])
    for name,file,n,flt in videos:
        ref=np.load(v2.HERE/f'real/{name}.npz')
        x=torch.from_numpy(np.load(P/f'{name}.npy'))
        starts=ref['starts']
        old=combine(forward(frozen,x).numpy(),n,starts)
        err=float(abs(old-ref['raw']).mean())
        print(name,'v2 reproduction MAE',err)
        assert err<.005
        raw=combine(forward(model,x).numpy(),n,starts)
        q=actions(torch.tensor(raw,dtype=torch.float32))
        a=axes(decode(q,model.mix.cpu()).numpy())
        assert np.isfinite(a).all() and len(a)==n
        np.savez(out/f'{name}.npz',axes=a,strength=q.numpy()[:,:K],raw=raw,names=names,starts=starts,cache_mae=err)
        np.savetxt(out/f'{name}.csv',np.c_[np.arange(n),np.arange(n)/30,a,q.numpy()],delimiter=',',fmt='%.6f',
          header=','.join(['frame','seconds',*cfg['axes'],*names,'heading_sin','heading_cos']),comments='')
        print(name,'level/hip_side/hip_twist/drop/bounce',np.round((abs(q.numpy()[:,[3,2,13,18,20]])>.35).mean(0),4))
    data=np.load(P/'labels.npz')
    q=actions(forward(model,read(data['idx'][D:])))
    np.savez(HERE/'prediction.npz',q=q.numpy(),pred=axes(decode(q,model.mix.cpu()).numpy()),names=names,ids=data['ids'][D:])
    x=torch.from_numpy(np.load(P/'paired.npy'))
    q=actions(forward(model,x))
    prev=old_actions(forward(frozen,x))
    np.savez(HERE/'paired.npz',q=q.numpy(),pred=axes(decode(q,model.mix.cpu()).numpy()),names=names,
        old=prev.numpy(),old_axes=axes(v2.decode(prev,frozen.mix.cpu()).numpy()))
if __name__=='__main__':run()
