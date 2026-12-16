"""Compare V3/V4 against the same targets, and export frame-aligned traces for the web player."""
from rigs import H,P,W,json,np,subprocess
from isolation import names,K,mix
from network import torch,Model,decode,actions,axes,read,restore,videos
import sys
sys.path.insert(0,str(H.parent/'semantic_v3'))
from infer import forward,combine
from metrics import stats,err
V3=H.parent/'semantic_v3'
dest=H/'real'
dest.mkdir(exist_ok=True)
def encode_hip():
    sys.path.insert(0,str(H.parents[1]/'checkpoint'))
    import reproduce
    src=W/'validation/hip_front_back/source.mp4'
    # Uniform frame numbers at 60 Hz. Keep the whole framing, including the cut-off legs.
    frames=subprocess.check_output(['ffmpeg','-v','error','-i',str(src),'-vf',
        r'select=not(mod(n\,2)),scale=224:378:flags=area,pad=224:384:0:3:color=0x808080',
        '-fps_mode','passthrough','-pix_fmt','rgb24','-an','-f','rawvideo','-'])
    rgb=np.frombuffer(frames,'u1').reshape(1020,384,224,3).copy()
    starts=np.unique(np.r_[np.arange(0,len(rgb)-239,72),len(rgb)-240])
    enc=reproduce.core()
    z=torch.cat([reproduce.features_rgb(enc,rgb[i:i+240]).cpu() for i in starts])
    return z,starts
def convert(q):
    q=actions(q)
    return q.numpy()[...,:K],axes(decode(q,torch.tensor(mix)).numpy())
def evaluate(q,a,y):
    return dict(mae=err(a.reshape(-1,6),y[...,-6:].reshape(-1,6)),actions={
        k:stats(q[...,i].ravel(),y[...,i].ravel()) for i,k in enumerate(names)})
@torch.inference_mode()
def run():
    history=json.loads((H/'history.json').read_text())
    assert history[-1]['step']==2500
    best=min(history,key=lambda r:r['dev'][-1])
    print('best',best)
    net=Model()
    net.load_state_dict(torch.load(H/'best.pt',map_location='cpu',weights_only=True))
    assert np.array_equal(net.mix.numpy(),mix)
    net=net.eval().cuda()
    lab=np.load(P/'labels.npz')
    ix=slice(int(lab['dev_end']),None)
    y=lab['labels'][ix]
    old=np.load(V3/'prediction.npz')
    assert np.array_equal(lab['ids'][ix],old['ids'])
    q,a=convert(forward(net,read(lab['idx'][ix])))
    np.savez(H/'prediction.npz',q=q,pred=a,ids=old['ids'],names=names)
    res={'best':best,'test_frames':int(y.shape[0]*y.shape[1]),'V4':evaluate(q,a,y),
         'V3':evaluate(old['q'],old['pred'],y)}
    for v in ['V3','V4']:
        print(v,res[v]['mae'],[(k,res[v]['actions'][k]['f1']) for k in ('hip_twist','chest_twist','level','hip_side','hip_hike')])
    (H/'comparison.json').write_text(json.dumps(res,allow_nan=False,indent=2))
    sample=json.loads((H/'samples/index.json').read_text(encoding='utf8'))
    rows=[r['row'] for r in sample]
    data=np.load(P/'all.npz')
    z=read(data['idx'][rows])
    prev=restore()
    for version,m in [('v3',prev),('v4',net)]:
        q,a=convert(forward(m,z))
        np.savez(P/f'samples_{version}.npz',q=q,axes=a,rows=rows,names=names)
    for name,file,n,flt in [*videos,('hip',None,1020,None)]:
        if name=='hip':
            x,starts=encode_hip()
        else:
            x=torch.from_numpy(np.load(W/f'semantic_v3/{name}.npy'))
            starts=np.load(V3/f'real/{name}.npz')['starts']
        for model,tag in [(net,name)]+([(prev,'hip_v3')] if name=='hip' else []):
            raw=combine(forward(model,x).numpy(),n,starts)
            q,a=convert(torch.tensor(raw,dtype=torch.float32))
            assert np.isfinite(a).all() and np.isfinite(q).all()
            np.savez(dest/f'{tag}.npz',axes=a,strength=q,names=names,starts=starts)
            print(tag,n,'peak',np.round(np.max(abs(q[:,[13,7,2,15]]),axis=0),3))
if __name__=='__main__':run()
