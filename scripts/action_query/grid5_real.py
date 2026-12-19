"""Evaluate the locked ensemble on six real clips. No real labels, no fitting."""
from grid5_model import *
from grid5_data import NAMES
from grid5_framing import CROP
from real_clips import KEYS,real_grid
from native_review import keys as stems,root
from scale_real import merge
import io
REAL=SAVE/'real'
def previous(k,n):
    base=SAVE.parent
    path=root/'outputs'/('vision191/v4_full.npz' if k=='real' else 'semantic_v4/real/'+stems[k]+'.npz')
    angles=np.load(path)['axes'][:,[4,5]].astype(float)
    arr=np.loadtxt(base/'roll8/grid'/f'{k}.csv',skiprows=1,delimiter=',')
    roll=np.loadtxt(base/'roll_scale/real_dance'/f'{k}.csv',skiprows=1,delimiter=',')
    assert len(roll)==len(arr)==n
    angles[:,1]=wrap(angles[:,1])
    t=np.minimum(np.arange(n),len(angles)-1)
    return np.column_stack([angles[t],roll[:,3],arr[:,2:4]])

def overlaps(k,p,starts,n):
    if k=='yaw':
        a=np.deg2rad(p.astype(float))
        return np.rad2deg(np.arctan2(merge(np.sin(a),starts,n),merge(np.cos(a),starts,n)))
    return merge(p,starts,n)

@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    REAL.mkdir(exist_ok=True,parents=True)
    nets={k:[load(k,s) for s in seeds] for k in TASKS}
    summary={}
    for name in ['black','black_portrait',*[k for k in KEYS if k!='black']]:
        key='black' if name=='black_portrait' else name
        path=CROP if key!=name else real_grid(name)
        with np.load(io.BytesIO(path.read_bytes())) as a:
            x=torch.from_numpy(a['x']).cuda()
            starts=a['starts'];n=int(a['n'])
        assert starts[0]==0 and starts[-1]+240==n and x.shape==(len(starts),30,84,768)
        old=previous(key,n)
        new=np.column_stack([overlaps(k,predict(k,models,x),starts,n) for k,models in nets.items()])
        del x
        assert np.isfinite(new).all() and np.isfinite(old).all() and (abs(new[:,:3])<=[40.01,180.01,25.01]).all()
        dest=REAL/(name+'.csv')
        head=','.join(['seconds',*TASKS,*('old_'+a for a in TASKS[:5])])
        tmp=dest.with_suffix('.partial.csv')
        np.savetxt(tmp,np.column_stack([np.arange(n)/30,new,old]),fmt='%.7f',header=head,comments='',delimiter=',')
        tmp.replace(dest)
        summary[name]=dict(n=n,windows=len(starts),pitch_std=np.std(new[:,0]).item())
        if key=='black':
            z=np.column_stack([old[:,0],new[:,0],new[:,-1]])[78*30:81*30]
            summary[name]['pitch_78_81']=dict(at79=z[30].tolist(),min=z.min(0).tolist(),max=z.max(0).tolist())
            print(name,'V4, GridPitch, base_pitch',np.round([z[30],z.min(0),z.max(0)],2),flush=True)
        if key=='portrait':
            print('RED 29.32',np.round(new[880],3),'old',np.round(old[880],3),flush=True)
        print(name,n,flush=True)
    atomic(REAL/'prediction.json',summary)

if __name__=='__main__':run()
