"""Re-run detection on fixed-height crops, and compare each arm with its full-view output."""
from refine import H,P,Q,SEEDS,selection,model,torch,np,geometry,sys
from real import clips,chunks,cv2,ortho
from evaluate import angle,yaw,wrap
import csv

cases=[('real90',6,10,13),('real85',50,54,57),('new',24,27,31),('new',102,105,108)]
def write(name,rows):
    with (Q/name).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def build():
    from extract import Extract
    ext=Extract()
    for nm,sec,_,_ in cases:
        cap=cv2.VideoCapture(str(clips[nm]));cap.set(1,sec*30)
        bank={k:[] for k in (100,75,60)}
        for i in range(0,300,25):
            batch=[]
            for j in range(25):
                ok,b=cap.read();assert ok
                batch.append(b)
            a=np.stack(batch)
            h,w=a.shape[1:3]
            for k,items in bank.items():
                r=ext(a[:,:round(h*k/100)])
                items.append({key:r[key] for key in ('z','crops','score','D')})
        cap.release()
        for k,items in bank.items():
            r={key:np.concatenate([a[key] for a in items]) for key in items[0]}
            # The physical principal point is unchanged when the bottom is cropped.
            r['x']=geometry(r['z'],r['crops'],r['score'],34,w,h)
            np.savez(P/f'live_{nm}_{sec}_{k}.npz',**r)
            print(nm,sec,k,sum(r['score']>.3),flush=True)

@torch.no_grad()
def infer(net,x,z,feats,idx,seg):
    ix=chunks(seg)
    w=np.hanning(27)[1:-1,None]
    rot=np.zeros((len(seg),6))
    for start in range(0,len(ix),20):
        ij=ix[start:start+20]
        f=torch.from_numpy(feats[idx[ij]]).float().cuda()
        kp=torch.from_numpy(z[idx[ij]]).float().cuda()
        y=net(torch.from_numpy(x[ij]).cuda(),(f,kp)).cpu().numpy()[:,:,3:]
        np.add.at(rot,ij.flatten(),(y*w).reshape(-1,6))
    return ortho(torch.from_numpy(rot)).numpy()

def predict():
    import preview
    models={m:min(selection(m),key=selection(m).get) for m in 'DEFG'}
    nets={m:model(m,s) for m,s in models.items()}
    # Use the same selection and reference track as last time, including the original D rotation.
    rows=[];tests=[]
    for nm in clips:
        data=np.load(P/f'{nm}_track.npz')
        x,idx,seg,valid=[data[k] for k in ['x','idx','seg','valid']]
        # Decode raw pixel coordinates from the RTMPose SimCC cache alone.
        score=np.load(P/f'{nm}_B.npy',mmap_mode='r')
        sx,sy=score[:,:,:384],score[:,:,384:]
        z=np.stack([sx.argmax(-1)*.5*224/192,(sy.argmax(-1)*.5-32)*224/192,
                    np.minimum(sx.max(-1),sy.max(-1))],axis=-1).astype('f')
        feats=np.load(P/f'{nm}_D.npy',mmap_mode='r')
        results={}
        for m,net in nets.items():
            r=infer(net,x,z,feats,idx,seg);r[~valid]=np.nan
            results[m]=r
            if m=='D':
                ref=np.load(H/f'{nm}_rot.npz')
                assert models[m]==int(ref['D_seed'])
                assert np.nanmax(abs(r-ref['D']))<.002
            d=wrap(np.diff(yaw(r)))
            for start,end in {'real90':[(10,13),(76,79)],'real85':[(54,57)],'new':[(27,31),(105,108)],'legs':[(262,263)]}[nm]:
                a=d[start*30:end*30]
                rows.append(dict(clip=nm,mode=m,seed=models[m],start=start,end=end,turn=a.sum(),peak=abs(a).max(),
                                 p99=np.nanpercentile(abs(d),99),jumps=int(np.sum(abs(d)>45))))
        print('real',nm,flush=True)
        np.savez(Q/f'{nm}_rot.npz',valid=valid,seg=seg,**results)
    write('turns.csv',rows)
    for nm,sec,start,end in cases:
        ref={};cache={}
        sl=slice(75,225)
        for k in (100,75,60):
            data=dict(np.load(P/f'live_{nm}_{sec}_{k}.npz'))
            for m,net in nets.items():
                r=infer(net,data['x'],data['z'],data['D'],np.arange(300),np.ones(300,int))
                if k==100:ref[m]=r
                e=angle(r[sl],ref[m][sl])
                dy=wrap(np.diff(yaw(r)))[(start-sec)*30:(end-sec)*30]
                tests.append(dict(clip=nm,sec=sec,keep=k,model=m,detected=int(sum(data['score'][sl]>.3)),
                                  mean=e.mean(),p95=np.percentile(e,95),yaw_gap=abs(wrap(yaw(r[sl])-yaw(ref[m][sl]))).mean(),
                                  net=dy.sum(),peak=abs(dy).max()))
                cache[f'{m}{k}']=r
        np.savez(Q/f'crop_{nm}_{sec}.npz',**cache)
    write('real_crop.csv',tests)
    preview.render(directory=Q,modes='DEFG',titles=['D   原空间网格','E   关节附近取样','F   置信度门控','G   取样 + 门控'])
if __name__=='__main__':
    if 'build' in sys.argv:build()
    if 'predict' in sys.argv:predict()
