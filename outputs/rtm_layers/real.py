"""Use identical cached detector tracks with the frozen RTMPose network for every arm."""
import sys, csv, time, json
from pathlib import Path
import numpy as np, cv2, torch
from train import H,W,P,Layer,ortho,geometry,M
O=H.parent
clips={'real90':O/'BV1FyHX6zEUN_0330-0500.mp4','real85':O/'BV1FyHX6zEUN_0735-0900.mp4',
       'new':W/'dino_new30.mp4','legs':O/'BV1rRhGekE4N.mp4'}

def build():
    from extract import Extract,ort,session
    ort.preload_dlls()
    ext=Extract.__new__(Extract)
    ext.rtm=session('rtm')
    for name,src in clips.items():
        if (P/f'{name}_track.npz').exists():continue
        path={'new':W/'dino_new.npz','legs':W/'leginputs.npz'}.get(name,O/f'{name}.npz')
        # Read only the original boxes, keypoints and scores.
        with np.load(path) as a:
            crops=a['crops'];score=a['scores'];z=a['points' if 'points' in a else 'z']
        cap=cv2.VideoCapture(str(src));n=len(crops)
        if name=='legs':
            with np.load(W/'legresults.npz') as old:seg=old['seg'];valid=old['valid']
        else:seg=np.ones(n,int);valid=score>.3
        start=time.time();idx=np.maximum.accumulate(np.where(valid,np.arange(n),0))
        bank={};check=[];features=[]
        for i in range(0,n,M):
            batch=[]
            for f in range(i,min(n,i+M)):
                ok,b=cap.read();assert ok
                batch.append(b)
            h,w=batch[0].shape[:2]
            ix=np.arange(i,i+M).clip(0,n-1)
            ims=np.stack(batch+[batch[-1]]*(M-len(batch)))
            box=crops[ix].copy()
            box[~valid[ix]]=[w*.5,h*.5,h]
            pred=ext(ims,box)
            check.extend(abs(pred['z'][:,:,:2]-z[ix,:,:2])[valid[ix]].flatten().tolist())
            for mode in 'BCD':
                if mode not in bank:
                    bank[mode]=np.lib.format.open_memmap(P/f'{name}_{mode}.npy',mode='w+',dtype='e',shape=(n,*pred[mode].shape[1:]))
                bank[mode][i:i+M]=pred[mode][:len(batch)]
            features.append(pred['z'][:len(batch)])
        cap.release()
        for x in bank.values():x.flush()
        kps=np.concatenate(features)
        gx=geometry(kps[idx],crops[idx],score[idx],34,w,h)
        np.savez(P/f'{name}_track.npz',x=gx,idx=idx,seg=seg,valid=valid)
        print('track',name,n,'avg keypoint diff (px)',np.mean(check),'sec',round(time.time()-start,1),flush=True)

def chunks(seg):
    groups=[]
    for k in np.unique(seg[seg>0]):
        seq=np.flatnonzero(seg==k)
        for ph in range(4):
            t=seq[ph::4]
            if not len(t):continue
            for q in range(0,len(t),8):
                groups.append(t[np.arange(q-12,q+13).clip(0,len(t)-1)])
    return np.stack(groups)

@torch.no_grad()
def predict():
    for name in clips:
        d=np.load(P/f'{name}_track.npz');x=d['x'];seg=d['seg'];idx=d['idx'];valid=d['valid']
        ix=chunks(seg)
        w=np.hanning(27)[1:-1,None]
        result={};out=H/f'{name}_rot.npz'
        for m in 'ABCD':
            logs=[json.loads((H/f'{m}{s}.json').read_text()) for s in [203,517,941]]
            seed=[203,517,941][int(np.argmin([min(v['rot'] for v in z['history']) for z in logs]))]
            ck=torch.load(H/f'{m}{seed}.pt',map_location='cpu',weights_only=True)
            net=Layer(m,ck['dim']);net.load_state_dict(ck['state']);net.cuda().eval()
            feats=np.load(P/f'{name}_{m}.npy',mmap_mode='r') if m!='A' else None
            rot=np.zeros((len(seg),6))
            for start in range(0,len(ix),20):
                ji=ix[start:start+20]
                f=None if feats is None else torch.from_numpy(feats[idx[ji]]).float().cuda()
                p=net(torch.from_numpy(x[ji]).cuda(),f).cpu().numpy()[:,:,3:]
                np.add.at(rot,ji.flatten(),(p*w).reshape(-1,6))
            r=ortho(torch.from_numpy(rot)).numpy()
            r[~valid]=np.nan
            result[m]=r
            result[m+'_seed']=seed
        np.savez(out,valid=valid,seg=seg,**result)
        print(name,len(seg),flush=True)

if __name__=='__main__':
    if 'build' in sys.argv:build()
    if 'predict' in sys.argv:predict()
